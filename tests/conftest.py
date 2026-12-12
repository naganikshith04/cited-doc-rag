"""Shared fixtures. FakeOllama (deterministic hash embeddings, scripted chat replies) lives in
citedrag.testing so the offline eval smoke mode can reuse it; it is re-exported here."""

import socket

import pytest

from citedrag.config import Settings
from citedrag.service import build_pipeline
from citedrag.testing import FakeOllama, make_pdf  # noqa: F401  (re-exported for tests)

DOC_A = (
    "FAISS performs exact nearest neighbour search with flat indexes. "
    "Reciprocal rank fusion combines two ranked lists into one."
)
DOC_B = "SQLite stores every chunk of text. The banana plantation exports fruit to many countries."


@pytest.fixture(autouse=True)
def _no_network(monkeypatch):
    def deny(*args, **kwargs):
        raise RuntimeError("network access attempted during tests")

    monkeypatch.setattr(socket.socket, "connect", deny)
    monkeypatch.setattr(socket.socket, "connect_ex", deny)


@pytest.fixture
def fake():
    return FakeOllama()


@pytest.fixture
def settings(tmp_path):
    return Settings(data_dir=str(tmp_path / "store"))


@pytest.fixture
def pipeline(settings, fake):
    return build_pipeline(settings, client=fake)
