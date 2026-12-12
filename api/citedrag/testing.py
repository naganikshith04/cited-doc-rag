"""Test doubles shipped with the package: a deterministic FakeOllama and a tiny PDF writer.

The offline eval smoke mode uses these too, so nothing here talks to a network.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections import deque

import numpy as np


class FakeOllama:
    """Duck-types the parts of ollama.Client that citedrag uses (embed, chat)."""

    def __init__(self, dim: int = 512, replies=None):
        self.dim = dim
        self.replies = deque(replies or [])
        self.chat_calls: list[dict] = []
        self.embed_calls: list[tuple[str, list[str]]] = []
        self.fail_embed = False
        self.fail_chat = False

    def vector(self, text: str) -> np.ndarray:
        text = re.sub(r"^search_(document|query): ", "", text)
        v = np.zeros(self.dim, dtype=np.float64)
        for w in re.findall(r"[a-z0-9]+", text.lower()) or ["<empty>"]:
            h = hashlib.md5(w.encode("utf-8")).digest()
            v[int.from_bytes(h[:4], "big") % self.dim] += 1.0 if h[4] & 1 else -1.0
        norm = np.linalg.norm(v)
        if norm == 0:
            v[0], norm = 1.0, 1.0
        return (v / norm).astype(np.float32)

    def embed(self, model: str, input, **kwargs):
        if self.fail_embed:
            raise ConnectionError("fake: embedding service down")
        texts = [input] if isinstance(input, str) else list(input)
        self.embed_calls.append((model, texts))
        return {"embeddings": [self.vector(t).tolist() for t in texts]}

    def chat(self, model: str, messages, format=None, options=None, **kwargs):
        if self.fail_chat:
            raise ConnectionError("fake: chat service down")
        self.chat_calls.append({"model": model, "messages": messages, "options": options})
        if self.replies:
            item = self.replies.popleft()
            if isinstance(item, Exception):
                raise item
            if callable(item):
                item = item(messages)
            if not isinstance(item, str):
                item = json.dumps(item)
            return {"message": {"content": item}}
        return {"message": {"content": self._default_reply(messages)}}

    @staticmethod
    def _default_reply(messages) -> str:
        """Extractive stand-in: answer with the first real sentence of excerpt c1, cited as c1."""
        user = messages[-1]["content"] if messages else ""
        m = re.search(r"<<<CHUNK c1>>>\n(.*?)\n<<<END CHUNK c1>>>", user, re.DOTALL)
        if "Reply with the JSON object only" in user or not m:
            m2 = re.search(r"<<<CHUNK c1>>>\n(.*?)\n<<<END CHUNK c1>>>", " ".join(x["content"] for x in messages), re.DOTALL)
            m = m2
        if not m:
            return json.dumps({"answer_sentences": [], "abstain": True})
        for part in re.split(r"(?<=[.!?])\s+|\n\s*\n", m.group(1)):
            if len(part.split()) >= 4 and not part.lstrip().startswith("#"):
                return json.dumps({"answer_sentences": [{"text": part.strip(), "citations": ["c1"]}], "abstain": False})
        return json.dumps({"answer_sentences": [], "abstain": True})


def make_pdf(pages: list[str]) -> bytes:
    """Build a minimal valid PDF with one line of Helvetica text per page (blank string = empty page)."""
    n = len(pages)
    kids = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objs: list[bytes] = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        f"<< /Type /Pages /Kids [{kids}] /Count {n} >>".encode(),
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    for i, text in enumerate(pages):
        esc = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({esc}) Tj ET".encode("latin-1", "replace") if text.strip() else b""
        objs.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> "
            f"/Contents {5 + 2 * i} 0 R >>".encode()
        )
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs):
        offsets.append(len(out))
        out += f"{i + 1} 0 obj\n".encode() + body + b"\nendobj\n"
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n".encode() + b"0000000000 65535 f \n"
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)
