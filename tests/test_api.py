from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from citedrag.app import create_app
from citedrag.service import build_pipeline
from conftest import DOC_A, DOC_B


@pytest.fixture
def client(pipeline):
    return TestClient(create_app(pipeline))


def upload(client, name, data, ctype="text/plain"):
    return client.post("/ingest", files={"file": (name, data, ctype)})


def test_ingest_ask_chunk_flow(client):
    r = upload(client, "notes.txt", DOC_A.encode())
    assert r.status_code == 200 and r.json()["chunks"] >= 1 and r.json()["dense_indexed"] is True
    assert client.get("/docs-list").json()[0]["name"] == "notes.txt"

    r = client.post("/ask", json={"question": "exact nearest neighbour search"})
    assert r.status_code == 200
    body = r.json()
    assert body["grounded"] is True and body["rejected_citation_count"] == 0 and body["degraded"] is None
    sent = body["answer_sentences"][0]
    assert sent["verdict"] == "supported" and sent["span"] is not None
    src = body["sources"][0]
    assert src["chunk_id"] in sent["citations"]
    assert src["bm25_rank"] == 1 and src["fused_rank"] == 1 and src["rrf_score"] > 0
    assert set(body["timings"]) == {"retrieval_ms", "generation_ms", "verification_ms", "total_ms"}

    chunk = client.get(f"/chunks/{src['chunk_id']}")
    assert chunk.status_code == 200 and chunk.json()["text"] == src["text"]
    assert chunk.json()["text"][sent["span"]["start"] : sent["span"]["end"]]


def test_disallowed_type_and_oversize_are_rejected(pipeline):
    small = build_pipeline(replace(pipeline.settings, max_upload_bytes=1000), client=pipeline.gateway.client)
    c = TestClient(create_app(small))
    assert upload(c, "evil.exe", b"MZ").status_code == 422
    assert upload(c, "big.txt", b"x" * 5000).status_code == 422
    assert c.post("/ingest", json={"a": 1}).status_code == 422


def test_ollama_failure_is_503_and_keeps_sources(client, fake):
    upload(client, "notes.txt", DOC_A.encode())
    fake.fail_chat = True
    r = client.post("/ask", json={"question": "exact nearest neighbour search"})
    assert r.status_code == 503
    assert "unreachable" in r.json()["detail"] and r.json()["sources"]


def test_cors_allows_only_the_ui_origin(client):
    ok = client.options("/ask", headers={"Origin": "http://localhost:3000", "Access-Control-Request-Method": "POST"})
    assert ok.headers.get("access-control-allow-origin") == "http://localhost:3000"
    bad = client.options("/ask", headers={"Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in bad.headers


def test_unknown_ids_are_404(client):
    assert client.get("/chunks/doesnotexist").status_code == 404
    assert client.delete("/docs/doesnotexist").status_code == 404


def test_doc_filter_limits_sources(client):
    a = upload(client, "a.txt", DOC_A.encode()).json()["doc_id"]
    upload(client, "b.txt", DOC_B.encode())
    body = client.post("/ask", json={"question": "search chunk text", "doc_ids": [a]}).json()
    assert body["sources"] and {s["doc_id"] for s in body["sources"]} == {a}


def test_sql_metacharacters_are_harmless(client):
    upload(client, "a.txt", DOC_A.encode())
    for q in ["'; DROP TABLE chunks; --", '" OR 1=1', "a:b AND (c", "%_\\"]:
        assert client.post("/ask", json={"question": q}).status_code == 200
    assert client.get("/docs-list").json()


def test_input_validation(client):
    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "   "}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 1001}).status_code == 422
    assert client.post("/ask", json={"question": "ok", "mode": "magic"}).status_code == 422


def test_delete_then_ask_has_no_sources(client):
    doc = upload(client, "a.txt", DOC_A.encode()).json()["doc_id"]
    assert client.delete(f"/docs/{doc}").status_code == 200
    body = client.post("/ask", json={"question": "exact nearest neighbour search"}).json()
    assert body["sources"] == [] and body["abstained"] is True


def test_health_and_openapi(client):
    assert client.get("/health").json()["status"] == "ok"
    schema = client.get("/openapi.json").json()
    assert {"/ingest", "/ask", "/docs-list", "/chunks/{chunk_id}", "/health"} <= set(schema["paths"])
