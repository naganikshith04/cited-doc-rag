import importlib.util
import socket
from pathlib import Path

import numpy as np
import pytest

from citedrag import envcheck
from citedrag.testing import FakeOllama


def test_fake_embeddings_deterministic_and_unit_norm():
    a, b = FakeOllama(), FakeOllama()
    v1 = a.embed("m", ["search_document: hello world", "search_query: other text"])["embeddings"]
    v2 = b.embed("m", ["search_document: hello world", "search_query: other text"])["embeddings"]
    assert v1 == v2
    for row in v1:
        assert np.linalg.norm(np.asarray(row)) == pytest.approx(1.0, abs=1e-5)


def test_fake_prefix_is_ignored_so_query_matches_document():
    f = FakeOllama()
    assert np.allclose(f.vector("search_document: same words"), f.vector("search_query: same words"))


def test_fts5_probe_true():
    assert envcheck.fts5_available() is True


def test_python_and_faiss_probes():
    assert envcheck.python_ok()[0] is True
    ok, detail = envcheck.faiss_ok()
    assert ok, detail


def test_no_socket_connections_possible():
    s = socket.socket()
    try:
        with pytest.raises(RuntimeError):
            s.connect(("127.0.0.1", 9))
    finally:
        s.close()


def test_check_env_prints_a_line_per_prerequisite(capsys):
    path = Path(__file__).resolve().parents[1] / "scripts" / "check_env.py"
    spec = importlib.util.spec_from_file_location("check_env_script", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    code = mod.main()
    out = capsys.readouterr().out
    for name in ("python", "faiss", "sqlite-fts5", "ollama"):
        assert f": " in out and name in out
    assert "[PASS] python" in out
    assert "[FAIL] ollama" in out  # no Ollama (and no network) in tests
    assert code == 1
