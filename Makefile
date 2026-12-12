.PHONY: test eval smoke serve web check

check:
	python scripts/check_env.py

test:
	python -m pytest

eval:
	python -m eval.run --model llama3.1:8b --runs 3

smoke:
	python -m eval.run --offline --out-dir eval/results

serve:
	python -m citedrag.server

web:
	cd web && npm install && npm run dev
