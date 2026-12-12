"""Gateway over the `ollama` package: batching, timeouts, prefixes, typed errors, optional disk cache."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import httpx
import numpy as np


class OllamaUnavailable(RuntimeError):
    """Ollama could not be reached or timed out."""


def _network_errors() -> tuple[type[BaseException], ...]:
    errs: list[type[BaseException]] = [ConnectionError, TimeoutError, OSError, httpx.HTTPError]
    try:
        import ollama

        errs.extend([ollama.ResponseError, ollama.RequestError])
    except Exception:  # pragma: no cover - ollama is a hard dependency
        pass
    return tuple(errs)


_NET_ERRORS = _network_errors()


def make_client(url: str, timeout: float):
    import ollama

    return ollama.Client(host=url, timeout=timeout)


class ChatCache:
    """On-disk cache keyed by (model, seed, prompt hash). Used by the eval harness only."""

    def __init__(self, directory: str | Path):
        self.dir = Path(directory)
        self.dir.mkdir(parents=True, exist_ok=True)

    def key(self, model: str, seed: int, messages: list[dict], schema: dict | None) -> str:
        blob = json.dumps([model, seed, messages, schema], sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def get(self, key: str) -> str | None:
        path = self.dir / f"{key}.json"
        if path.exists():
            return json.loads(path.read_text(encoding="utf-8"))["content"]
        return None

    def put(self, key: str, content: str) -> None:
        (self.dir / f"{key}.json").write_text(json.dumps({"content": content}), encoding="utf-8")


class Gateway:
    def __init__(self, client, embed_model: str, gen_model: str, batch_size: int = 32, cache: ChatCache | None = None):
        self.client = client
        self.embed_model = embed_model
        self.gen_model = gen_model
        self.batch_size = batch_size
        self.cache = cache

    def embed(self, texts: list[str], kind: str) -> np.ndarray:
        """kind is 'document' or 'query'; applies nomic-embed-text prefixes, then L2-normalises."""
        if kind not in ("document", "query"):
            raise ValueError("kind must be 'document' or 'query'")
        prefix = f"search_{kind}: "
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [prefix + t for t in texts[i : i + self.batch_size]]
            try:
                resp = self.client.embed(model=self.embed_model, input=batch)
                rows.extend(resp["embeddings"])
            except _NET_ERRORS as exc:
                raise OllamaUnavailable(f"Embedding model unreachable: {exc}") from exc
        if not rows:
            return np.zeros((0, 0), dtype=np.float32)
        arr = np.asarray(rows, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return (arr / norms).astype(np.float32)

    def chat(self, messages: list[dict], schema: dict | None = None, model: str | None = None, seed: int = 7) -> str:
        model = model or self.gen_model
        key = None
        if self.cache is not None:
            key = self.cache.key(model, seed, messages, schema)
            hit = self.cache.get(key)
            if hit is not None:
                return hit
        try:
            resp = self.client.chat(
                model=model,
                messages=messages,
                format=schema,
                options={"temperature": 0, "seed": seed},
            )
            content = resp["message"]["content"]
        except _NET_ERRORS as exc:
            raise OllamaUnavailable(f"Language model unreachable: {exc}") from exc
        if self.cache is not None and key is not None:
            self.cache.put(key, content)
        return content
