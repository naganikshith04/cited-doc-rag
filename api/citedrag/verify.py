"""Two-stage citation verifier.

Stage 1 (deterministic): cited IDs must be in the retrieved set; claim sentences need a citation.
Stage 2 (lexical support): for each (sentence, cited chunk) compute
  content_share  = share of the sentence's content tokens (stopwords removed, light stemming) found in the chunk
  entity_share   = share of the sentence's numbers and capitalised names/acronyms found in the chunk
and map them through the thresholds in config.Thresholds to supported / partial / rejected.
An optional LLM yes/no entailment call (different model from the generator) can downgrade
`supported` to `partial`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from .config import Thresholds
from .parsing import sentence_spans

STOPWORDS = frozenset(
    """a about above after again all also am an and any are as at be because been before being below between both but
    by can could did do does doing down during each few for from further had has have having he her here hers him his
    how i if in into is it its itself just me more most my no nor not of off on once only or other our out over own same
    she should so some such than that the their them then there these they this those through to too under until up
    very was we were what when where which while who whom why will with would you your""".split()
)

_WORD = re.compile(r"[A-Za-z][A-Za-z0-9\-_]*")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def stem(w: str) -> str:
    for suf in ("ing", "edly", "ed", "ly", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            return w[: -len(suf)]
    return w


def content_tokens(text: str) -> set[str]:
    return {stem(w) for w in re.findall(r"[a-z]+", text.lower()) if w not in STOPWORDS and len(w) > 1}


def numbers(text: str) -> set[str]:
    return {n.replace(",", "") for n in _NUMBER.findall(text)}


def entities(text: str) -> set[str]:
    out: set[str] = set()
    for idx, m in enumerate(_WORD.finditer(text)):
        w = m.group()
        letters = re.sub(r"[^A-Za-z]", "", w)
        if len(letters) >= 2 and letters.isupper():
            out.add(w.lower())
        elif idx > 0 and w[0].isupper():
            out.add(w.lower())
    return out


@dataclass
class Support:
    content_share: float
    entity_share: float
    verdict: str
    span: tuple[int, int] | None = None
    matched: list[tuple[int, int]] = field(default_factory=list)


def _verdict(content: float, ent: float, th: Thresholds) -> str:
    if content >= th.supported_content and ent >= th.supported_entities:
        return "supported"
    if content >= th.partial_content and ent >= th.partial_entities:
        return "partial"
    return "rejected"


def best_span(sentence: str, chunk_text: str) -> tuple[tuple[int, int] | None, list[tuple[int, int]]]:
    stoks = content_tokens(sentence)
    snums = numbers(sentence)
    best: tuple[int, int, int] | None = None  # (overlap, start, end)
    for s, e in sentence_spans(chunk_text):
        overlap = len(stoks & content_tokens(chunk_text[s:e])) + len(snums & numbers(chunk_text[s:e]))
        if overlap > 0 and (best is None or overlap > best[0]):
            best = (overlap, s, e)
    if best is None:
        return None, []
    _, s, e = best
    matched: list[tuple[int, int]] = []
    for m in re.finditer(r"[A-Za-z]+", chunk_text[s:e]):
        w = m.group().lower()
        if w not in STOPWORDS and stem(w) in stoks:
            matched.append((s + m.start(), s + m.end()))
    for m in _NUMBER.finditer(chunk_text[s:e]):
        if m.group().replace(",", "") in snums:
            matched.append((s + m.start(), s + m.end()))
    matched.sort()
    return (s, e), matched


def score_support(sentence: str, chunk_text: str, th: Thresholds) -> Support:
    stoks = content_tokens(sentence)
    ctoks = content_tokens(chunk_text)
    content = len(stoks & ctoks) / len(stoks) if stoks else 1.0
    snums = numbers(sentence)
    sents = entities(sentence)
    total = len(snums) + len(sents)
    chunk_words = {w.lower() for w in _WORD.findall(chunk_text)}
    found = len(snums & numbers(chunk_text)) + len(sents & chunk_words)
    ent = found / total if total else 1.0
    verdict = _verdict(content, ent, th)
    span, matched = best_span(sentence, chunk_text) if verdict != "rejected" else (None, [])
    return Support(content, ent, verdict, span, matched)


def is_claim(sentence: str, th: Thresholds) -> bool:
    return len(content_tokens(sentence)) >= th.claim_min_tokens or bool(numbers(sentence))


_RANK = {"supported": 2, "partial": 1, "rejected": 0}


def verify_answer(
    sentences: list[dict],
    chunks_by_id: dict[str, str],
    th: Thresholds,
    entail: Callable[[str, str], bool] | None = None,
) -> tuple[list[dict], int]:
    """sentences: [{text, citations}]. Returns (verdict dicts, rejected_citation_count).

    Verdicts: supported, partial, rejected, uncited, and noclaim (a short non-factual sentence with no citation).
    """
    results: list[dict] = []
    rejected_total = 0
    for s in sentences:
        text = s["text"]
        cites = list(dict.fromkeys(s.get("citations") or []))
        out = {
            "text": text,
            "citations": cites,
            "verdict": "uncited",
            "content_share": None,
            "entity_share": None,
            "supporting_chunk": None,
            "span": None,
            "matched": [],
            "rejected_citations": [],
            "reason": "",
        }
        if not cites:
            if is_claim(text, th):
                out["reason"] = "No citation for a factual claim."
            else:
                out["verdict"] = "noclaim"
                out["reason"] = "Not a factual claim; no citation needed."
            results.append(out)
            continue
        best: tuple[str, Support] | None = None
        for cid in cites:
            if cid not in chunks_by_id:
                out["rejected_citations"].append(cid)
                continue
            sup = score_support(text, chunks_by_id[cid], th)
            if sup.verdict == "supported" and entail is not None and not entail(text, chunks_by_id[cid]):
                sup.verdict = "partial"
            if sup.verdict == "rejected":
                out["rejected_citations"].append(cid)
            if best is None or (_RANK[sup.verdict], sup.content_share) > (_RANK[best[1].verdict], best[1].content_share):
                best = (cid, sup)
        rejected_total += len(out["rejected_citations"])
        if best is None:
            out["verdict"] = "rejected"
            out["reason"] = "Cited chunk " + ", ".join(out["rejected_citations"]) + " was not among the retrieved chunks."
        else:
            cid, sup = best
            out.update(
                verdict=sup.verdict,
                content_share=round(sup.content_share, 3),
                entity_share=round(sup.entity_share, 3),
                supporting_chunk=cid if sup.verdict != "rejected" else None,
            )
            if sup.span is not None:
                out["span"] = {"start": sup.span[0], "end": sup.span[1]}
                out["matched"] = [[a, b] for a, b in sup.matched]
            if sup.verdict == "rejected":
                out["reason"] = (
                    f"Cited text does not support the claim (content overlap {sup.content_share:.0%}, "
                    f"figures and names {sup.entity_share:.0%})."
                )
            elif sup.verdict == "partial":
                out["reason"] = (
                    f"Only partly supported (content overlap {sup.content_share:.0%}, "
                    f"figures and names {sup.entity_share:.0%})."
                )
        results.append(out)
    return results, rejected_total


def failing(verdicts: list[dict]) -> list[dict]:
    """Sentences that need a retry. A sentence that also cites a fabricated or rejected chunk counts too, even when
    another of its citations supports it, so a bad citation is never passed off as grounded."""
    return [v for v in verdicts
            if v["verdict"] in ("rejected", "uncited", "partial") or v.get("rejected_citations")]
