"""Prerequisite probes used by scripts/check_env.py and the tests."""

from __future__ import annotations

import sqlite3
import sys


def python_ok() -> tuple[bool, str]:
    v = sys.version_info
    return v >= (3, 12), f"Python {v.major}.{v.minor}.{v.micro} (need 3.12 or later)"


def faiss_ok() -> tuple[bool, str]:
    try:
        import faiss

        return True, f"faiss {getattr(faiss, '__version__', '?')} imports"
    except Exception as exc:
        return False, f"import faiss failed ({exc}). On Windows use WSL or conda; see README."


def fts5_available() -> bool:
    try:
        con = sqlite3.connect(":memory:")
        try:
            con.execute("CREATE VIRTUAL TABLE t USING fts5(x)")
        finally:
            con.close()
        return True
    except sqlite3.Error:
        return False


def ollama_ok(url: str, models: list[str], timeout: float = 3.0) -> tuple[bool, str]:
    import httpx

    try:
        resp = httpx.get(url.rstrip("/") + "/api/tags", timeout=timeout)
        resp.raise_for_status()
        have = {m.get("name", "") for m in resp.json().get("models", [])}
    except Exception as exc:
        return False, f"Ollama not reachable at {url} ({exc})"
    missing = [m for m in models if m not in have and f"{m}:latest" not in have]
    if missing:
        return False, "Ollama reachable but models not pulled: " + ", ".join(missing)
    return True, "Ollama reachable, models present: " + ", ".join(models)
