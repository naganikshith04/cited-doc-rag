"""Print a PASS/FAIL line for each prerequisite. Exit code 1 if any required check fails."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "api"))

from citedrag import envcheck  # noqa: E402
from citedrag.config import Settings  # noqa: E402


def main() -> int:
    s = Settings.from_env()
    checks = [
        ("python", *envcheck.python_ok()),
        ("faiss", *envcheck.faiss_ok()),
        ("sqlite-fts5", envcheck.fts5_available(), "FTS5 virtual tables available" if envcheck.fts5_available() else "SQLite build lacks FTS5"),
        ("ollama", *envcheck.ollama_ok(s.ollama_url, [s.gen_model, s.embed_model])),
    ]
    failed = False
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")
        failed = failed or not ok
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
