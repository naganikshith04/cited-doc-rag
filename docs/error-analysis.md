# Error analysis

Status: **not yet written from real data.** No live Ollama run has been committed, so there are no real failures to cite. I am not inventing examples.

## Procedure for the first real run

1. Run `make eval`. Read `eval/results/results.md`.
2. For every question where hybrid retrieval misses a gold chunk, a grounded answer is wrong, or the verifier disagrees with the manual labels in `eval/spot_check.csv`, add an entry below with the real question ID (`q01`...`u10`), the model output and the verdict.
3. Group the entries into: wrong retrieval, false reject, missed unsupported claim.
4. Adjust `Thresholds` in `api/citedrag/config.py` using the **dev** questions only (`eval/splits.json`), then re-run and report the **held-out** numbers in the README.
5. Record the old and new threshold values here, with the reason.

## Entries

None yet.
