"""SQLite store: docs, chunks, FTS5 sparse index (kept in sync by triggers), meta."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .parsing import Chunk

SCHEMA = """
CREATE TABLE IF NOT EXISTS docs(
  id TEXT PRIMARY KEY, name TEXT NOT NULL, sha TEXT NOT NULL, added_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks(
  id TEXT PRIMARY KEY,
  doc_id TEXT NOT NULL REFERENCES docs(id) ON DELETE CASCADE,
  ord INTEGER NOT NULL, text TEXT NOT NULL,
  char_start INTEGER NOT NULL, char_end INTEGER NOT NULL, page INTEGER,
  faiss_id INTEGER NOT NULL);
CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc_id);
CREATE INDEX IF NOT EXISTS chunks_faiss ON chunks(faiss_id);
CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY, value TEXT);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
  text, content='chunks', content_rowid='rowid', tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
  INSERT INTO chunks_fts(rowid, text) VALUES (new.rowid, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
  INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.rowid, old.text);
END;
"""

_FTS_OPERATORS = {"AND", "OR", "NOT", "NEAR"}


def faiss_id_for(chunk_id: str) -> int:
    """Positive int64 from the first 8 bytes of the SHA-1 of the chunk ID."""
    return int.from_bytes(hashlib.sha1(chunk_id.encode("utf-8")).digest()[:8], "big") & 0x7FFFFFFFFFFFFFFF


def fts_query(query: str) -> str:
    """Tokens only, FTS operators dropped, each token double-quoted, OR-ed together."""
    tokens = [t for t in re.findall(r"\w+", query or "") if t not in _FTS_OPERATORS][:64]
    return " OR ".join('"' + t + '"' for t in tokens)


def _marks(n: int) -> str:
    return ",".join("?" * n)


class Store:
    def __init__(self, path: str | Path):
        self.path = str(path)
        Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as con:
            con.executescript(SCHEMA)

    @contextmanager
    def connect(self):
        """One connection per call/request."""
        con = sqlite3.connect(self.path, timeout=10)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA foreign_keys=ON")
        try:
            yield con
            con.commit()
        except Exception:
            con.rollback()
            raise
        finally:
            con.close()

    # -- writes ---------------------------------------------------------
    def add_doc(self, doc_id: str, name: str, sha: str, chunks: list[Chunk]) -> None:
        """Idempotent: replaces any previous version of the document in one transaction."""
        with self.connect() as con:
            con.execute("DELETE FROM docs WHERE id = ?", (doc_id,))
            con.execute(
                "INSERT INTO docs(id, name, sha, added_at) VALUES (?, ?, ?, ?)",
                (doc_id, name, sha, datetime.now(timezone.utc).isoformat()),
            )
            con.executemany(
                "INSERT INTO chunks(id, doc_id, ord, text, char_start, char_end, page, faiss_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (c.id, c.doc_id, c.ord, c.text, c.char_start, c.char_end, c.page, faiss_id_for(c.id))
                    for c in chunks
                ],
            )

    def delete_doc(self, doc_id: str) -> bool:
        with self.connect() as con:
            cur = con.execute("DELETE FROM docs WHERE id = ?", (doc_id,))
            return cur.rowcount > 0

    def set_meta(self, key: str, value: str) -> None:
        with self.connect() as con:
            con.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value))

    def clear_meta(self, key: str) -> None:
        with self.connect() as con:
            con.execute("DELETE FROM meta WHERE key = ?", (key,))

    # -- reads ----------------------------------------------------------
    def get_meta(self, key: str) -> str | None:
        with self.connect() as con:
            row = con.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
            return row["value"] if row else None

    def get_doc(self, doc_id: str) -> dict | None:
        with self.connect() as con:
            row = con.execute("SELECT id, name, sha, added_at FROM docs WHERE id = ?", (doc_id,)).fetchone()
            return dict(row) if row else None

    def list_docs(self) -> list[dict]:
        with self.connect() as con:
            rows = con.execute(
                "SELECT d.id, d.name, d.sha, d.added_at, "
                "(SELECT COUNT(*) FROM chunks c WHERE c.doc_id = d.id) AS chunks "
                "FROM docs d ORDER BY d.added_at, d.name"
            ).fetchall()
            return [dict(r) for r in rows]

    def counts(self) -> dict[str, int]:
        with self.connect() as con:
            return {
                "docs": con.execute("SELECT COUNT(*) FROM docs").fetchone()[0],
                "chunks": con.execute("SELECT COUNT(*) FROM chunks").fetchone()[0],
                "fts": con.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0],
            }

    def chunk_count(self) -> int:
        return self.counts()["chunks"]

    def get_chunks(self, ids: list[str]) -> dict[str, dict]:
        if not ids:
            return {}
        with self.connect() as con:
            rows = con.execute(
                "SELECT c.id, c.doc_id, c.ord, c.text, c.char_start, c.char_end, c.page, d.name AS doc_name "
                "FROM chunks c JOIN docs d ON d.id = c.doc_id WHERE c.id IN (" + _marks(len(ids)) + ")",
                list(ids),
            ).fetchall()
            return {r["id"]: dict(r) for r in rows}

    def get_chunk(self, chunk_id: str) -> dict | None:
        return self.get_chunks([chunk_id]).get(chunk_id)

    def all_chunks(self) -> list[dict]:
        with self.connect() as con:
            rows = con.execute("SELECT id, text, faiss_id FROM chunks ORDER BY doc_id, ord").fetchall()
            return [dict(r) for r in rows]

    def faiss_ids_for_docs(self, doc_ids: list[str]) -> list[int]:
        if not doc_ids:
            return []
        with self.connect() as con:
            rows = con.execute(
                "SELECT faiss_id FROM chunks WHERE doc_id IN (" + _marks(len(doc_ids)) + ")", list(doc_ids)
            ).fetchall()
            return [r["faiss_id"] for r in rows]

    def faiss_map(self, faiss_ids: list[int]) -> dict[int, str]:
        if not faiss_ids:
            return {}
        with self.connect() as con:
            rows = con.execute(
                "SELECT faiss_id, id FROM chunks WHERE faiss_id IN (" + _marks(len(faiss_ids)) + ")",
                [int(i) for i in faiss_ids],
            ).fetchall()
            return {r["faiss_id"]: r["id"] for r in rows}

    def bm25(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[tuple[str, int]]:
        """Top-k (chunk_id, bm25_rank), rank starting at 1. The doc filter is part of the WHERE
        clause, so it is applied before ordering and LIMIT."""
        match = fts_query(query)
        if not match or k <= 0:
            return []
        sql = (
            "SELECT c.id AS id, bm25(chunks_fts) AS score FROM chunks_fts "
            "JOIN chunks c ON c.rowid = chunks_fts.rowid WHERE chunks_fts MATCH ?"
        )
        params: list = [match]
        if doc_ids is not None and not doc_ids:
            return []  # an explicit empty selection means no documents, not all of them
        if doc_ids:
            sql += " AND c.doc_id IN (" + _marks(len(doc_ids)) + ")"
            params.extend(doc_ids)
        sql += " ORDER BY score, c.id LIMIT ?"
        params.append(int(k))
        with self.connect() as con:
            rows = con.execute(sql, params).fetchall()
        return [(r["id"], rank) for rank, r in enumerate(rows, start=1)]
