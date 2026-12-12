"""Load and validate the question set; resolve (doc, quote) labels to chunk IDs at run time."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from citedrag.parsing import Chunk, ParsedDoc, chunk_document, parse_document

ROOT = Path(__file__).resolve().parents[1]
CORPUS_DIR = ROOT / "data" / "eval"
QUESTIONS_PATH = ROOT / "eval" / "questions.jsonl"
SPLITS_PATH = ROOT / "eval" / "splits.json"
CATEGORIES = ("single", "paraphrase", "multi_chunk", "lure", "unanswerable")


@dataclass
class CorpusDoc:
    name: str
    doc_id: str
    data: bytes
    parsed: ParsedDoc
    chunks: list[Chunk]


def load_questions(path: Path = QUESTIONS_PATH) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_splits(path: Path = SPLITS_PATH) -> dict[str, list[str]]:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_question(q: dict) -> list[str]:
    errors: list[str] = []
    for key, typ in (("id", str), ("question", str), ("category", str), ("answerable", bool), ("gold", list), ("facts", list)):
        if not isinstance(q.get(key), typ):
            errors.append(f"{q.get('id', '?')}: field '{key}' missing or not {typ.__name__}")
    if errors:
        return errors
    if q["category"] not in CATEGORIES:
        errors.append(f"{q['id']}: unknown category {q['category']}")
    if q["answerable"] != (q["category"] != "unanswerable"):
        errors.append(f"{q['id']}: 'answerable' disagrees with category")
    if q["answerable"] and not q["gold"]:
        errors.append(f"{q['id']}: answerable question has no gold span")
    if q["answerable"] and not q["facts"]:
        errors.append(f"{q['id']}: answerable question has no required facts")
    if not q["answerable"] and (q["gold"] or q["facts"]):
        errors.append(f"{q['id']}: unanswerable question must have no gold spans or facts")
    if q["category"] == "multi_chunk" and len(q["gold"]) < 2:
        errors.append(f"{q['id']}: multi_chunk needs at least two gold spans")
    for g in q["gold"]:
        if not (isinstance(g, dict) and isinstance(g.get("doc"), str) and isinstance(g.get("quote"), str) and g["quote"]):
            errors.append(f"{q['id']}: malformed gold entry")
    return errors


def build_corpus(size: int, overlap: int, corpus_dir: Path = CORPUS_DIR) -> dict[str, CorpusDoc]:
    import hashlib

    corpus: dict[str, CorpusDoc] = {}
    paths = sorted(p for p in corpus_dir.iterdir() if p.suffix.lower() in (".md", ".pdf"))
    for path in paths:
        data = path.read_bytes()
        doc_id = hashlib.sha256(data).hexdigest()[:12]
        parsed = parse_document(path.name, data)
        corpus[path.name] = CorpusDoc(path.name, doc_id, data, parsed, chunk_document(doc_id, parsed, size, overlap))
    return corpus


def resolve_gold(q: dict, corpus: dict[str, CorpusDoc]) -> tuple[list[tuple[str, int, int]], set[str]]:
    """Returns ([(doc, char_start, char_end)], {chunk ids overlapping any span})."""
    spans: list[tuple[str, int, int]] = []
    ids: set[str] = set()
    for g in q["gold"]:
        doc = corpus[g["doc"]]
        start = doc.parsed.text.find(g["quote"])
        if start < 0:
            raise ValueError(f"{q['id']}: quote not found in {g['doc']}")
        end = start + len(g["quote"])
        spans.append((g["doc"], start, end))
        ids.update(c.id for c in doc.chunks if c.char_start < end and c.char_end > start)
    return spans, ids
