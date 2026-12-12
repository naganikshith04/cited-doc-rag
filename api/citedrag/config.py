"""Settings and verifier thresholds. Everything configurable comes from the environment."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

MAX_QUESTION_CHARS = 1000


@dataclass(frozen=True)
class Thresholds:
    """Verdict thresholds for the lexical support check.

    content_*: share of the sentence's content tokens (stopwords removed, light stemming)
               that appear in the cited chunk.
    entities_*: share of the sentence's numbers and capitalised names found in the chunk.
    A sentence is `supported` when both shares reach the supported values, `partial` when
    both reach the partial values, otherwise `rejected`.
    Defaults are initial values chosen by hand; tune them on the dev split only.
    """

    supported_content: float = 0.60
    partial_content: float = 0.35
    supported_entities: float = 1.00
    partial_entities: float = 0.50
    claim_min_tokens: int = 3

    def to_dict(self) -> dict:
        return asdict(self)


def _env(name: str, default: str) -> str:
    value = os.environ.get(name)
    return value if value not in (None, "") else default


@dataclass(frozen=True)
class Settings:
    ollama_url: str = "http://127.0.0.1:11434"
    gen_model: str = "llama3.1:8b"
    embed_model: str = "nomic-embed-text"
    entail_model: str = ""
    data_dir: str = "data/store"
    host: str = "127.0.0.1"
    port: int = 8000
    timeout: float = 120.0
    cors_origins: tuple[str, ...] = ("http://localhost:3000",)
    chunk_size: int = 800
    chunk_overlap: int = 120
    top_k: int = 5
    seed: int = 7
    max_upload_bytes: int = 10 * 1024 * 1024
    max_question_chars: int = MAX_QUESTION_CHARS
    thresholds: Thresholds = field(default_factory=Thresholds)

    @property
    def db_path(self) -> Path:
        return Path(self.data_dir) / "citedrag.db"

    @property
    def index_path(self) -> Path:
        return Path(self.data_dir) / "faiss.index"

    @classmethod
    def from_env(cls) -> "Settings":
        d = cls()
        origins = tuple(
            o.strip() for o in _env("CITEDRAG_CORS_ORIGINS", ",".join(d.cors_origins)).split(",") if o.strip()
        )
        return cls(
            ollama_url=_env("OLLAMA_URL", d.ollama_url),
            gen_model=_env("CITEDRAG_GEN_MODEL", d.gen_model),
            embed_model=_env("CITEDRAG_EMBED_MODEL", d.embed_model),
            entail_model=_env("CITEDRAG_ENTAIL_MODEL", d.entail_model),
            data_dir=_env("CITEDRAG_DATA_DIR", d.data_dir),
            host=_env("CITEDRAG_HOST", d.host),
            port=int(_env("CITEDRAG_PORT", str(d.port))),
            timeout=float(_env("CITEDRAG_TIMEOUT", str(d.timeout))),
            cors_origins=origins,
            chunk_size=int(_env("CITEDRAG_CHUNK_SIZE", str(d.chunk_size))),
            chunk_overlap=int(_env("CITEDRAG_CHUNK_OVERLAP", str(d.chunk_overlap))),
            top_k=int(_env("CITEDRAG_TOP_K", str(d.top_k))),
            seed=int(_env("CITEDRAG_SEED", str(d.seed))),
        )
