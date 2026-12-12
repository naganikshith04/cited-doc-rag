"""FastAPI service. Uploads are parsed with the standard library (no multipart dependency)."""

from __future__ import annotations

from email import policy
from email.parser import BytesParser
from typing import Literal, Optional

from fastapi import FastAPI, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from . import __version__
from .config import MAX_QUESTION_CHARS, Settings
from .ollama_client import OllamaUnavailable
from .parsing import InvalidUpload
from .service import Pipeline, QuestionError, build_pipeline


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=MAX_QUESTION_CHARS)
    doc_ids: Optional[list[str]] = Field(default=None, max_length=50)
    mode: Literal["bm25", "dense", "hybrid"] = "hybrid"


class SpanOut(BaseModel):
    start: int
    end: int


class SentenceOut(BaseModel):
    text: str
    citations: list[str]
    verdict: str
    content_share: Optional[float] = None
    entity_share: Optional[float] = None
    supporting_chunk: Optional[str] = None
    span: Optional[SpanOut] = None
    matched: list[list[int]] = []
    rejected_citations: list[str] = []
    reason: str = ""


class SourceOut(BaseModel):
    label: str
    chunk_id: str
    doc_id: str
    doc_name: str
    text: str
    char_start: int
    char_end: int
    page: Optional[int] = None
    bm25_rank: Optional[int] = None
    dense_rank: Optional[int] = None
    rrf_score: float
    fused_rank: int


class AskResponse(BaseModel):
    question: str
    mode: str
    model: str
    abstained: bool
    abstain_message: Optional[str] = None
    grounded: Optional[bool] = None
    answer_sentences: list[SentenceOut]
    failing_sentences: list[SentenceOut]
    rejected_citation_count: int
    degraded: Optional[str] = None
    attempts: int
    sources: list[SourceOut]
    timings: dict[str, float]


class IngestResponse(BaseModel):
    doc_id: str
    name: str
    chunks: int
    dense_indexed: bool


class DocOut(BaseModel):
    id: str
    name: str
    sha: str
    added_at: str
    chunks: int


class ChunkOut(BaseModel):
    id: str
    doc_id: str
    doc_name: str
    ord: int
    text: str
    char_start: int
    char_end: int
    page: Optional[int] = None


async def read_upload(request: Request, max_bytes: int) -> tuple[str | None, bytes]:
    ctype = request.headers.get("content-type", "")
    if not ctype.lower().startswith("multipart/form-data"):
        raise InvalidUpload("Send the file as multipart/form-data with a field named 'file'.")
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > max_bytes + 65536:
        raise InvalidUpload(f"File is larger than the {max_bytes // (1024 * 1024)} MB limit.")
    body = bytearray()
    async for part in request.stream():
        body += part
        if len(body) > max_bytes + 65536:
            raise InvalidUpload(f"File is larger than the {max_bytes // (1024 * 1024)} MB limit.")
    header = b"Content-Type: " + ctype.encode("latin-1", "replace") + b"\r\nMIME-Version: 1.0\r\n\r\n"
    msg = BytesParser(policy=policy.HTTP).parsebytes(header + bytes(body))
    if not msg.is_multipart():
        raise InvalidUpload("Malformed multipart body.")
    for part in msg.iter_parts():
        if part.get_param("name", header="content-disposition") == "file":
            payload = part.get_payload(decode=True)
            return part.get_filename(), payload if isinstance(payload, bytes) else b""
    raise InvalidUpload("Missing form field 'file'.")


def create_app(pipeline: Pipeline | None = None, settings: Settings | None = None) -> FastAPI:
    settings = settings or (pipeline.settings if pipeline else Settings.from_env())
    pipe = pipeline or build_pipeline(settings)
    app = FastAPI(title="citedrag", version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type"],
    )

    @app.exception_handler(OllamaUnavailable)
    async def _unavailable(request: Request, exc: OllamaUnavailable):
        return JSONResponse(status_code=503, content={"detail": str(exc), "sources": getattr(exc, "sources", [])})

    @app.exception_handler(InvalidUpload)
    async def _bad_upload(request: Request, exc: InvalidUpload):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.exception_handler(QuestionError)
    async def _bad_question(request: Request, exc: QuestionError):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.get("/health")
    def health() -> dict:
        return pipe.health()

    @app.post("/ingest", response_model=IngestResponse)
    async def ingest(request: Request):
        filename, data = await read_upload(request, settings.max_upload_bytes)
        return await run_in_threadpool(pipe.ingest, filename, data)

    @app.get("/docs-list", response_model=list[DocOut])
    def docs_list():
        return pipe.list_docs()

    @app.delete("/docs/{doc_id}")
    def delete_doc(doc_id: str):
        if not pipe.delete_doc(doc_id):
            raise HTTPException(status_code=404, detail="Unknown document.")
        return {"deleted": doc_id}

    @app.post("/ask", response_model=AskResponse)
    def ask(body: AskRequest):
        return pipe.ask(body.question, body.doc_ids, body.mode)

    @app.get("/chunks/{chunk_id}", response_model=ChunkOut)
    def get_chunk(chunk_id: str):
        chunk = pipe.get_chunk(chunk_id)
        if chunk is None:
            raise HTTPException(status_code=404, detail="Unknown chunk.")
        return {**chunk, "id": chunk_id}

    return app
