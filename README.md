# cited-doc-rag

![tests](https://github.com/naganikshith04/cited-doc-rag/actions/workflows/ci.yml/badge.svg)

A local RAG service that answers document questions with citations **checked against the retrieved text**. Retrieval is SQLite FTS5 (BM25) plus a FAISS dense index, fused with Reciprocal Rank Fusion. Generation runs on a local Ollama model. A verifier then checks every claim against the chunk it cites, and a claim whose citation does not hold up is marked, retried once, and finally reported as `grounded: false`. It is never silently dropped.

Built with AI assistance.

## What it does

- Ingests `.txt`, `.md` and `.pdf` (10 MB cap), chunks them sentence-aware (default 800 characters, 120 overlap) with stable chunk IDs.
- Answers with BM25, FAISS, or fused retrieval. Per-document filters are applied inside the BM25 query and the FAISS search, before ranking.
- Asks the model for JSON sentences with citations. Document text is delimited and labelled untrusted data in the prompt.
- Verifies each sentence: cited IDs must have been retrieved, claims need a citation, and the cited chunk must contain the claim's content words, numbers and names. Verdicts: `supported`, `partial`, `rejected`, `uncited` (plus `noclaim` for short non-factual sentences).
- Serves a small Next.js page ("Assay"): click a claim and a line is drawn to the matching span in the source chunk, with BM25, FAISS and fused-RRF bars on each source card.

Everything runs on `127.0.0.1`. No cloud calls.

## Quickstart

Requirements: Python 3.11+ (3.12 recommended), Node 22+ for the web UI, [Ollama](https://ollama.com).

```bash
ollama pull llama3.1:8b
ollama pull nomic-embed-text

python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e . --no-deps
cp .env.example .env            # optional: every setting has a default

make check      # PASS/FAIL for Python, faiss, SQLite FTS5 and Ollama
make test       # whole suite, offline (FakeOllama, no network)
make serve      # API on http://127.0.0.1:8000
make web        # UI on http://localhost:3000
```

On Windows without `make`, use `./tasks.ps1 test`, `./tasks.ps1 serve` and so on.

**faiss-cpu on Windows.** `faiss-cpu==1.16.1` may not have a wheel for your Windows/Python combination. If `pip install` fails or `import faiss` does not work, use WSL2 (Ubuntu) or a conda environment (`conda install -c conda-forge faiss-cpu`), then run the same commands there. `make check` tells you which prerequisite is missing.

## Architecture

```
            upload                                   question
              |                                         |
        parse + normalise                    +----------+----------+
        sentence-aware chunker               |                     |
              |                         SQLite FTS5 (BM25)    FAISS IndexIDMap(FlatIP)
        SQLite: docs, chunks, meta  <--- source of truth ---> rebuilt from SQLite if out of sync
              |                              \                   /
              |                               Reciprocal Rank Fusion  (fusion.py, own code)
              |                                         |
              |                       Ollama chat, JSON schema, temperature 0, fixed seed
              |                                         |
              |                  verifier: stage 1 (IDs, uncited)  stage 2 (lexical support + span)
              |                                         |
              +---------------------------------> FastAPI  --->  Next.js "Assay" page
```

| Module | Role |
| --- | --- |
| `api/citedrag/parsing.py` | parsers, normalisation with offset map, chunker, upload validation |
| `api/citedrag/store.py` | SQLite schema, FTS5 triggers, query sanitiser, filtered BM25 |
| `api/citedrag/dense.py` | FAISS index, persistence, self-healing, ID selectors |
| `api/citedrag/fusion.py`, `retrieval.py` | RRF and `retrieve(query, k, doc_ids, mode)` with degraded-mode reporting |
| `api/citedrag/generate.py` | prompt, schema, tolerant parsing, repair retry |
| `api/citedrag/verify.py` | the citation verifier; thresholds live in `config.py` |
| `api/citedrag/app.py` | FastAPI app |
| `eval/` | question set, labels, metrics, harness |

### Verifier thresholds

For each (sentence, cited chunk): `content` is the share of the sentence's content tokens (stopwords removed, light stemming) found in the chunk. `figures` is the share of its numbers and capitalised names found in the chunk.

| verdict | rule (defaults in `Thresholds`) |
| --- | --- |
| supported | content >= 0.60 and figures = 1.00 |
| partial | content >= 0.35 and figures >= 0.50 |
| rejected | anything else, or the cited ID was never retrieved |
| uncited | a claim sentence (3+ content tokens, or a number) with no citation |

These are initial hand-picked values, not tuned ones. See [docs/error-analysis.md](docs/error-analysis.md). An optional entailment call (`CITEDRAG_ENTAIL_MODEL`, must differ from the generator) can downgrade `supported` to `partial`.

### API

| Endpoint | Purpose |
| --- | --- |
| `POST /ingest` | multipart upload, field `file`; 422 for bad type, size or a corrupt PDF |
| `GET /docs-list`, `DELETE /docs/{id}` | list or remove documents (404 for unknown IDs) |
| `POST /ask` | `{question, doc_ids?, mode?}` returns sentences with verdicts and spans, sources with `bm25_rank`, `dense_rank`, `rrf_score`, `fused_rank`, plus `grounded`, `rejected_citation_count`, `degraded`, `attempts` and timings |
| `GET /chunks/{id}` | chunk text and offsets |
| `GET /health` | counts and model names |

`/ask` returns 503 (with the already retrieved sources) when Ollama is unreachable. The OpenAPI schema is at `/openapi.json`. CORS allows only `http://localhost:3000` by default.

## Beyond the original

[pgvectorfast](https://github.com/mitdbg/pgvectorfast) is a Postgres extension for vector search with performance enhancements built on a buffer pool (Calico). It lives inside the database and concerns how fast vectors are fetched. This project is a different layer: a service-level RAG pipeline that borrows one idea, filtered search where the filter is applied before ranking, and adds what a database extension does not do:

- **Citation verification.** Fabricated IDs, citations to retrieved-but-irrelevant chunks, number mismatches and uncited claims are caught, retried once, and reported. I did not find a documented rejection step in the RAG tools I looked at; I am not making claims about them beyond that.
- **Hybrid retrieval as a service.** SQLite FTS5 + FAISS + hand-written RRF. No Postgres build, no Linux-only preload, no Docker.
- **Visible fusion.** Every source shows its BM25 rank, FAISS rank and fused score, and the UI links each claim to its supporting span.
- **Graceful degradation.** If Ollama is down, BM25 results are still returned with `degraded: "bm25_only"`.
- **A rerunnable eval** with a verifier on/off ablation and a held-out split, and a fully offline test suite.

## Evaluation

Method (see `eval/run.py`):

- 50 answerable and 10 unanswerable questions over three short notes in `data/eval/` (sources and licence in [data/README.md](data/README.md)). Gold evidence is labelled as `(doc, quote)` and resolved to chunk IDs at run time, so changing the chunk size cannot break labels. Categories: single, paraphrase, multi-chunk, lure, unanswerable.
- Retrieval: recall@5 (a question counts as a hit when any gold chunk is in the top 5), MRR, counts and Wilson 95% intervals for BM25-only, FAISS-only and RRF.
- Generation: for each question, N runs at temperature 0 with a fixed seed. Reported as mean and spread: grounded-answer rate (by the lexical verifier), answer correctness (required fact strings present), correct-abstention rate on unanswerable questions, and citation precision. Verifier on versus off.
- Chunk-size ablation (300, 600 and 800 characters; 800 is the service default and the primary size for generation) for retrieval.
- A 10-answer spot-check sheet (`eval/spot_check.csv`) for manual labelling, so the verifier does not only grade itself.
- Thresholds are tuned on the dev half of `eval/splits.json` only; held-out numbers are reported separately.

Results are added after the first real run. No numbers are quoted here yet, because the harness has not been run against a live Ollama model in this repository's history. Reproduce with:

```bash
make eval      # python -m eval.run --model llama3.1:8b --runs 3
```

This writes `eval/results/<date>.json` and `eval/results/results.md` with the model tags and the Ollama version. `make smoke` (`--offline`) runs the same code against a fake model for CI; its output is flagged `smoke: true` and is not a result.

## Limitations

- The support check is lexical. It can miss a paraphrase that shares few words, and it can accept a lexically similar but wrong claim. The optional entailment call is off by default.
- Only 50 + 10 questions over three short notes written for this repo, labelled by one person, so intervals will be wide and the corpus is easy compared with real PDFs.
- Local model output varies between runs even at temperature 0; that is why runs are repeated and the spread is reported.
- `faiss-cpu` may lack a Windows wheel; use WSL2 or conda.
- No OCR: scanned PDFs yield no text. The index is flat and exact, so search cost grows linearly with chunk count.
- No authentication, because the service is meant to run on localhost only.
- The web UI is TypeScript (`npm run typecheck` runs `tsc --noEmit`, also in CI). Superseded `.js` stubs remain in `web/` and can be deleted. On narrow screens the specimen stacks under the answer instead of becoming a bottom sheet, and the claim-to-span line is hidden there.
- README screenshots and the manual accessibility/responsive pass (1280px and 390px) are still to do: I could not run a browser while building this.
- The eval corpus is three short notes written for this repo, not third-party PDFs. The multi-chunk questions (q33-q42) are tested to resolve to at least two distinct chunks at the default chunk size.
- The live Ollama run (`make eval`) and the manual labels in `eval/spot_check.csv` have not been done yet.
- `docs/error-analysis.md` is empty of examples until a real eval run produces failures to analyse.

## License

MIT, see [LICENSE](LICENSE).
