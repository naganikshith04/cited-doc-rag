# Data

## `eval/` corpus

Three short reference notes written for this project (so the licence is clean) and released under the MIT licence of this repository:

| File | Topic | Source | Licence |
| --- | --- | --- | --- |
| `eval/sqlite_fts5.md` | SQLite FTS5 basics | Original text by the repo author, summarising public SQLite documentation | MIT (this repo) |
| `eval/faiss.md` | FAISS index basics | Original text by the repo author, summarising public FAISS documentation | MIT (this repo) |
| `eval/rrf.md` | Rank fusion and retrieval metrics | Original text by the repo author | MIT (this repo) |

The notes are small on purpose. They are not third-party PDFs, so the eval measures a tiny corpus; the README says so under Limitations.

## Labels

`eval/questions.jsonl` holds 50 answerable and 10 unanswerable questions. Each answerable question names its gold evidence as `(doc, quote)`. At run time the quote is located in the normalised document to get a character span, and the span is mapped to whichever chunks overlap it. Labels never contain chunk IDs, so changing the chunk size does not break them.

Categories: `single`, `paraphrase` (low lexical overlap), `multi_chunk` (two evidence spans placed in different parts of a note, so they resolve to separate chunks at the default 800-character size; checked in `tests/test_eval.py`), `lure` (shares words with a wrong passage), `unanswerable`.

`eval/splits.json` fixes the dev and held-out split. Verifier thresholds may be tuned on dev only.

## Optional public benchmarks

BEIR SciFact and HotpotQA are not bundled and are not needed for v1.
