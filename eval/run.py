"""Evaluation harness.

Live:    python -m eval.run --model llama3.1:8b --runs 3     (needs Ollama with the models pulled)
Offline: python -m eval.run --offline                        (FakeOllama smoke test, NOT results)
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import tempfile
from datetime import date
from pathlib import Path

from citedrag.config import Settings, Thresholds
from citedrag.service import build_pipeline

from . import metrics
from .data import ROOT, build_corpus, load_questions, load_splits, resolve_gold

MODES = ("bm25", "dense", "hybrid")
PRIMARY_CHUNK = 800  # the service default chunk size
ABLATION_CHUNKS = (300, 600, 800)


def _settings(tmp: str, size: int, gen_model: str, embed_model: str, url: str, seed: int) -> Settings:
    return Settings(
        ollama_url=url, gen_model=gen_model, embed_model=embed_model, data_dir=tmp,
        chunk_size=size, chunk_overlap=int(size * 0.15), top_k=5, seed=seed,
    )


def _ingest_corpus(pipe, corpus) -> None:
    for doc in corpus.values():
        pipe.ingest(doc.name, doc.data)


def retrieval_records(pipe, questions: list[dict], gold: dict[str, set[str]]) -> dict[str, dict[str, dict]]:
    out: dict[str, dict[str, dict]] = {m: {} for m in MODES}
    for q in questions:
        if not q["answerable"]:
            continue
        for mode in MODES:
            ranked = [h.chunk_id for h in pipe.retriever.retrieve(q["question"], k=10, mode=mode).hits]
            out[mode][q["id"]] = {
                "hit5": metrics.hit_at_k(ranked, gold[q["id"]], 5),
                "rr": metrics.reciprocal_rank(ranked, gold[q["id"]]),
            }
    return out


def summarise_retrieval(records: dict[str, dict[str, dict]], ids: set[str]) -> dict:
    res = {}
    for mode, per_q in records.items():
        rows = [v for qid, v in per_q.items() if qid in ids]
        hits, n = sum(r["hit5"] for r in rows), len(rows)
        lo, hi = metrics.wilson(hits, n)
        res[mode] = {
            "recall_at_5": hits / n if n else 0.0, "hits": hits, "n": n,
            "wilson95": [round(lo, 4), round(hi, 4)],
            "mrr": sum(r["rr"] for r in rows) / n if n else 0.0,
        }
    return res


def gen_record(ans: dict, q: dict, gold: set[str]) -> dict:
    text = " ".join(s["text"] for s in ans["answer_sentences"]).lower()
    cited = [c for s in ans["answer_sentences"] for c in s["citations"]]
    return {
        "abstained": ans["abstained"],
        "grounded": ans["grounded"],
        "correct": (not ans["abstained"]) and all(f.lower() in text for f in q["facts"]) if q["answerable"] else None,
        "precision": metrics.citation_precision(cited, gold) if q["answerable"] else None,
        "rejected": ans["rejected_citation_count"],
        "answer": " ".join(s["text"] for s in ans["answer_sentences"]),
        "cited": cited,
    }


def summarise_generation(runs: list[dict[str, dict]], ids: set[str], qmap: dict[str, dict], key: str) -> dict:
    def per_run(fn):
        vals = []
        for rec in runs:
            v = fn([r for qid, r in rec[key].items() if qid in ids and r is not None], rec[key])
            if v is not None:
                vals.append(v)
        m, s = metrics.mean_std(vals)
        return {"mean": round(m, 4), "std": round(s, 4), "per_run": [round(x, 4) for x in vals]}

    def answerable(rows):
        return [r for r in rows if r["correct"] is not None]

    out = {
        "answerable_n": len([q for q in ids if qmap[q]["answerable"]]),
        "unanswerable_n": len([q for q in ids if not qmap[q]["answerable"]]),
        "correctness": per_run(lambda rows, _: (sum(r["correct"] for r in answerable(rows)) / len(answerable(rows))) if answerable(rows) else None),
        "citation_precision": per_run(
            lambda rows, _: (lambda ps: sum(ps) / len(ps) if ps else None)([r["precision"] for r in answerable(rows) if r["precision"] is not None])
        ),
        "correct_abstention": per_run(
            lambda rows, _: (lambda un: sum(r["abstained"] for r in un) / len(un) if un else None)([r for r in rows if r["correct"] is None])
        ),
    }
    if key == "on":
        out["grounded_rate"] = per_run(
            lambda rows, _: (sum(bool(r["grounded"]) for r in answerable(rows)) / len(answerable(rows))) if answerable(rows) else None
        )
    return out


def ollama_version(url: str) -> str:
    import httpx

    try:
        return str(httpx.get(url.rstrip("/") + "/api/version", timeout=5).json().get("version", "unknown"))
    except Exception:
        return "unknown"


def run_eval(args) -> dict:
    questions = load_questions()
    qmap = {q["id"]: q for q in questions}
    splits = load_splits()
    subsets = {"all": set(qmap), "dev": set(splits["dev"]), "heldout": set(splits["heldout"])}
    if args.offline:
        from citedrag.testing import FakeOllama

        client, gen_model, embed_model, url = FakeOllama(), "fake-generator", "fake-embedder", "offline"
        version = "fake"
    else:
        from citedrag.ollama_client import make_client

        url = args.ollama_url
        client, gen_model, embed_model = make_client(url, args.timeout), args.model, args.embed_model
        version = ollama_version(url)
    runs = 1 if args.offline else args.runs
    ablation: dict[str, dict] = {}
    primary_records = None
    gen_runs: list[dict] = []
    spot: list[dict] = []

    for size in ABLATION_CHUNKS:
        corpus = build_corpus(size, int(size * 0.15))
        gold = {q["id"]: resolve_gold(q, corpus)[1] for q in questions if q["answerable"]}
        with tempfile.TemporaryDirectory() as tmp:
            pipe = build_pipeline(_settings(tmp, size, gen_model, embed_model, url, args.seed), client=client,
                                  cache_dir=ROOT / "data" / "cache" if (args.cache and not args.offline) else None)
            _ingest_corpus(pipe, corpus)
            recs = retrieval_records(pipe, questions, gold)
            ablation[str(size)] = summarise_retrieval(recs, subsets["all"])
            if size == PRIMARY_CHUNK:
                primary_records = recs
                for r in range(runs):
                    rec = {"on": {}, "off": {}}
                    for q in questions:
                        g = gold.get(q["id"], set())
                        on = pipe.ask(q["question"], mode="hybrid", verify=True)
                        rec["on"][q["id"]] = gen_record(on, q, g)
                        off = pipe.ask(q["question"], mode="hybrid", verify=False)
                        rec["off"][q["id"]] = gen_record(off, q, g)
                    gen_runs.append(rec)

    assert primary_records is not None
    first = gen_runs[0]["on"]
    answered = sorted(qid for qid, r in first.items() if not r["abstained"])
    for qid in random.Random(args.seed).sample(answered, min(10, len(answered))):
        spot.append({"question_id": qid, "question": qmap[qid]["question"], "answer": first[qid]["answer"],
                     "cited_chunks": " ".join(first[qid]["cited"]), "verifier_grounded": first[qid]["grounded"],
                     "manual_label (grounded/not)": ""})

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {
        "smoke": bool(args.offline),
        "note": "SMOKE TEST on FakeOllama (deterministic fake model). These numbers are NOT results." if args.offline
        else "Live run against a local Ollama server.",
        "date": date.today().isoformat(),
        "models": {"generator": gen_model, "embedder": embed_model},
        "ollama_version": version,
        "runs": runs,
        "seed": args.seed,
        "chunking": {"primary_chunk_size": PRIMARY_CHUNK, "overlap_ratio": 0.15, "ablation_sizes": list(ABLATION_CHUNKS)},
        "thresholds": Thresholds().to_dict(),
        "counts": {
            "answerable": sum(q["answerable"] for q in questions),
            "unanswerable": sum(not q["answerable"] for q in questions),
            "per_category": {c: sum(q["category"] == c for q in questions) for c in sorted({q["category"] for q in questions})},
        },
        "retrieval": {name: summarise_retrieval(primary_records, ids) for name, ids in subsets.items()},
        "generation": {
            name: {k: summarise_generation(gen_runs, ids, qmap, k) for k in ("on", "off")} for name, ids in subsets.items()
        },
        "chunk_size_ablation": ablation,
    }
    stem = "smoke" if args.offline else results["date"]
    (out_dir / f"{stem}.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / ("smoke.md" if args.offline else "results.md")).write_text(render_md(results), encoding="utf-8")
    spot_path = out_dir / "smoke_spot_check.csv" if args.offline else ROOT / "eval" / "spot_check.csv"
    with spot_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(spot[0].keys()) if spot else ["question_id"])
        w.writeheader()
        w.writerows(spot)
    return results


def _pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def render_md(r: dict) -> str:
    lines = ["# Eval results" if not r["smoke"] else "# SMOKE TEST (not results)", "", r["note"], "",
             f"- generator: `{r['models']['generator']}`  embedder: `{r['models']['embedder']}`  ollama: `{r['ollama_version']}`",
             f"- runs: {r['runs']}  seed: {r['seed']}  date: {r['date']}",
             f"- questions: {r['counts']['answerable']} answerable + {r['counts']['unanswerable']} unanswerable "
             f"{r['counts']['per_category']}", ""]
    for split in ("all", "dev", "heldout"):
        lines += [f"## Retrieval ({split})", "", "| mode | recall@5 | hits/n | Wilson 95% | MRR |", "| --- | --- | --- | --- | --- |"]
        for mode, v in r["retrieval"][split].items():
            lines.append(f"| {mode} | {_pct(v['recall_at_5'])} | {v['hits']}/{v['n']} | {v['wilson95'][0]:.3f}-{v['wilson95'][1]:.3f} | {v['mrr']:.3f} |")
        lines.append("")
    for split in ("all", "dev", "heldout"):
        g = r["generation"][split]
        lines += [f"## Generation ({split}, mean ± std over {r['runs']} run(s))", "", "| metric | verifier on | verifier off |", "| --- | --- | --- |"]
        for name in ("grounded_rate", "correctness", "citation_precision", "correct_abstention"):
            on, off = g["on"].get(name), g["off"].get(name)
            fmt = lambda v: "n/a" if v is None else f"{_pct(v['mean'])} ± {_pct(v['std'])}"
            lines.append(f"| {name} | {fmt(on)} | {fmt(off)} |")
        lines.append("")
    lines += ["## Chunk-size ablation (recall@5, all answerable)", "", "| chunk size | " + " | ".join(MODES) + " |", "| --- | --- | --- | --- |"]
    for size, per in r["chunk_size_ablation"].items():
        lines.append(f"| {size} | " + " | ".join(f"{_pct(per[m]['recall_at_5'])} ({per[m]['hits']}/{per[m]['n']})" for m in MODES) + " |")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="citedrag evaluation")
    p.add_argument("--model", default="llama3.1:8b")
    p.add_argument("--embed-model", default="nomic-embed-text")
    p.add_argument("--ollama-url", default=Settings.from_env().ollama_url)
    p.add_argument("--timeout", type=float, default=120.0)
    p.add_argument("--runs", type=int, default=3)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--offline", action="store_true", help="FakeOllama smoke mode (not results)")
    p.add_argument("--cache", action="store_true", help="cache chat replies on disk (makes repeated runs identical)")
    p.add_argument("--out-dir", default=str(ROOT / "eval" / "results"))
    args = p.parse_args(argv)
    res = run_eval(args)
    print(("SMOKE TEST (not results)" if res["smoke"] else "Eval complete") + f": wrote results to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
