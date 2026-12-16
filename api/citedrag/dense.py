"""FAISS dense index (IndexIDMap over IndexFlatIP) that self-heals from SQLite."""

from __future__ import annotations

import os
import threading
from pathlib import Path

import faiss
import numpy as np

from .ollama_client import Gateway
from .parsing import Chunk
from .store import Store, faiss_id_for


class DenseIndex:
    def __init__(self, store: Store, gateway: Gateway, path: str | Path):
        self.store = store
        self.gateway = gateway
        self.path = Path(path)
        self.lock = threading.RLock()
        self.index: faiss.Index | None = None
        self._loaded = False
        self._synced = False

    # -- persistence ----------------------------------------------------
    def _load(self) -> None:
        if self._loaded:
            return
        self._loaded = True
        self.index = None
        if self.path.exists():
            try:
                self.index = faiss.read_index(str(self.path))
            except Exception:  # corrupt file: treated as missing, rebuilt by sync()
                self.index = None

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if self.index is None:
            if self.path.exists():
                self.path.unlink()
            return
        tmp = str(self.path) + ".tmp"
        faiss.write_index(self.index, tmp)
        os.replace(tmp, self.path)

    def _record_meta(self) -> None:
        if self.index is None:
            self.store.clear_meta("embed_model")
            self.store.clear_meta("embed_dim")
        else:
            self.store.set_meta("embed_model", self.gateway.embed_model)
            self.store.set_meta("embed_dim", str(self.index.d))

    # -- consistency ----------------------------------------------------
    def sync(self) -> bool:
        """Make the index agree with SQLite (count, model, dimension). Returns True if rebuilt."""
        with self.lock:
            if self._synced:
                return False
            self._load()
            n = self.store.chunk_count()
            model = self.store.get_meta("embed_model")
            dim = self.store.get_meta("embed_dim")
            if self.index is None:
                ok = n == 0
            else:
                ok = self.index.ntotal == n and model == self.gateway.embed_model and dim == str(self.index.d)
            rebuilt = False
            if not ok:
                self._rebuild()
                rebuilt = True
            self._synced = True
            return rebuilt

    def _rebuild(self) -> None:
        rows = self.store.all_chunks()
        if not rows:
            self.index = None
        else:
            vecs = self.gateway.embed([r["text"] for r in rows], "document")
            ids = np.asarray([r["faiss_id"] for r in rows], dtype=np.int64)
            index = faiss.IndexIDMap(faiss.IndexFlatIP(int(vecs.shape[1])))
            index.add_with_ids(vecs, ids)
            self.index = index
        self._save()
        self._record_meta()

    def rebuild(self) -> None:
        with self.lock:
            self._load()
            self._rebuild()
            self._synced = True

    # -- mutation -------------------------------------------------------
    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        try:
            vecs = self.gateway.embed([c.text for c in chunks], "document")
        except Exception:
            self._synced = False  # index no longer matches SQLite; rebuilt on next sync
            raise
        ids = np.asarray([faiss_id_for(c.id) for c in chunks], dtype=np.int64)
        with self.lock:
            self._load()
            if self.index is None:
                self.index = faiss.IndexIDMap(faiss.IndexFlatIP(int(vecs.shape[1])))
            else:
                self.index.remove_ids(ids)
            self.index.add_with_ids(vecs, ids)
            self._save()
            self._record_meta()

    def remove(self, faiss_ids: list[int]) -> None:
        if not faiss_ids:
            return
        with self.lock:
            self._load()
            if self.index is None:
                return
            self.index.remove_ids(np.asarray(faiss_ids, dtype=np.int64))
            if self.index.ntotal == 0 and self.store.chunk_count() == 0:
                self.index = None
            self._save()
            self._record_meta()

    # -- search ---------------------------------------------------------
    def search(self, query: str, k: int, doc_ids: list[str] | None = None) -> list[tuple[str, int]]:
        """Ranked (chunk_id, dense_rank), rank starting at 1."""
        self.sync()
        qvec = self.gateway.embed([query], "query")
        with self.lock:
            index = self.index
            if index is None or index.ntotal == 0 or k <= 0:
                return []
            allowed: set[int] | None = None
            if doc_ids is not None:  # an explicit empty selection means no documents, not all of them
                allowed = set(self.store.faiss_ids_for_docs(list(doc_ids)))
                if not allowed:
                    return []
            k_eff = min(k, index.ntotal)
            labels = None
            if allowed is not None:
                try:
                    selector = faiss.IDSelectorBatch(np.asarray(sorted(allowed), dtype=np.int64))
                    params = faiss.SearchParameters()
                    params.sel = selector
                    _, labels = index.search(qvec, k_eff, params=params)
                except Exception:
                    labels = None  # fall back to post-filtering below
                if labels is None:
                    _, labels = index.search(qvec, index.ntotal)
            else:
                _, labels = index.search(qvec, k_eff)
        found = [int(i) for i in labels[0] if int(i) != -1]
        if allowed is not None:
            found = [i for i in found if i in allowed]
            if len(found) < min(k, len(allowed)):
                # selector path returned too little: exact post-filter fallback
                with self.lock:
                    _, labels = index.search(qvec, index.ntotal)
                found = [i for i in (int(x) for x in labels[0]) if i != -1 and i in allowed]
        found = found[:k]
        mapping = self.store.faiss_map(found)
        out: list[tuple[str, int]] = []
        for i in found:
            if i in mapping:
                out.append((mapping[i], len(out) + 1))
        return out
