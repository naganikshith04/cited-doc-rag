"""Document parsing, normalisation with offset mapping, and the sentence-aware chunker."""

from __future__ import annotations

import hashlib
import io
import os
import re
import unicodedata
from dataclasses import dataclass, field

ALLOWED_EXTENSIONS = frozenset({".txt", ".md", ".pdf"})
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


class InvalidUpload(ValueError):
    """The uploaded file is not acceptable (type, size or unparsable content)."""


@dataclass
class Normalised:
    text: str
    offsets: list[int]  # offsets[i] = index in the original string of text[i]
    original_length: int

    def to_original(self, i: int) -> int:
        return self.offsets[i] if i < len(self.offsets) else self.original_length


def normalise(raw: str) -> Normalised:
    """CRLF/CR -> LF, Unicode NFC, control characters -> space, keeping an offset map."""
    out: list[str] = []
    offs: list[int] = []
    i, n = 0, len(raw)
    while i < n:
        ch = raw[i]
        if ch == "\r":
            out.append("\n")
            offs.append(i)
            i += 2 if raw[i + 1 : i + 2] == "\n" else 1
            continue
        j = i + 1
        while j < n and unicodedata.combining(raw[j]):
            j += 1
        for c in unicodedata.normalize("NFC", raw[i:j]):
            if c not in "\n\t" and unicodedata.category(c) in ("Cc", "Cf"):
                c = " "
            out.append(c)
            offs.append(i)
        i = j
    return Normalised("".join(out), offs, n)


@dataclass
class ParsedDoc:
    text: str
    page_starts: list[tuple[int, int]] = field(default_factory=list)  # (char offset, page number)
    is_pdf: bool = False

    def page_of(self, pos: int) -> int | None:
        if not self.is_pdf:
            return None
        page = None
        for start, number in self.page_starts:
            if start <= pos:
                page = number
            else:
                break
        return page


@dataclass(frozen=True)
class Chunk:
    id: str
    doc_id: str
    ord: int
    text: str
    char_start: int
    char_end: int
    page: int | None


def safe_name(name: str | None) -> str:
    """Strip any directory part and unsafe characters so a filename can never be a path."""
    base = (name or "").replace("\\", "/").split("/")[-1]
    base = "".join(ch for ch in base if ch.isprintable()).strip().strip(".")
    root, ext = os.path.splitext(base)
    base = root[:100] + ext.lower()[:10]
    return base or "upload"


def validate_upload(filename: str | None, data: bytes, max_bytes: int = MAX_UPLOAD_BYTES) -> str:
    name = safe_name(filename)
    ext = os.path.splitext(name)[1].lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise InvalidUpload(f"Unsupported file type '{ext or 'none'}'. Allowed: .txt, .md, .pdf.")
    if len(data) > max_bytes:
        raise InvalidUpload(f"File is larger than the {max_bytes // (1024 * 1024)} MB limit.")
    return name


def parse_document(name: str, data: bytes) -> ParsedDoc:
    ext = os.path.splitext(name)[1].lower()
    if ext == ".pdf":
        return _parse_pdf(data)
    text = data.decode("utf-8-sig", errors="replace")
    return ParsedDoc(normalise(text).text, [(0, 1)], False)


def _parse_pdf(data: bytes) -> ParsedDoc:
    try:
        from pypdf import PdfReader

        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise InvalidUpload("Encrypted PDFs are not supported.")
        parts: list[str] = []
        starts: list[tuple[int, int]] = []
        pos = 0
        for number, page in enumerate(reader.pages, start=1):
            text = normalise(page.extract_text() or "").text.strip()
            if not text:
                continue  # whitespace-only page
            if parts:
                pos += 2
            starts.append((pos, number))
            parts.append(text)
            pos += len(text)
        return ParsedDoc("\n\n".join(parts), starts, True)
    except InvalidUpload:
        raise
    except Exception as exc:  # pypdf raises many error types for corrupt input
        raise InvalidUpload("Could not parse the PDF; it may be corrupt.") from exc


_SEP = re.compile(r"(?<=[.!?])\s+|\n[ \t]*\n")


def sentence_spans(text: str) -> list[tuple[int, int]]:
    spans: list[tuple[int, int]] = []

    def add(s: int, e: int) -> None:
        while s < e and text[s].isspace():
            s += 1
        while e > s and text[e - 1].isspace():
            e -= 1
        if e > s:
            spans.append((s, e))

    pos = 0
    for m in _SEP.finditer(text):
        add(pos, m.start())
        pos = m.end()
    add(pos, len(text))
    return spans


def _hard_split(text: str, s: int, e: int, size: int) -> list[tuple[int, int]]:
    pieces: list[tuple[int, int]] = []
    pos = s
    while pos < e:
        end = min(pos + size, e)
        if end < e:
            cut = max(text.rfind(" ", pos + 1, end), text.rfind("\n", pos + 1, end))
            if cut > pos:
                end = cut
        a, b = pos, end
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if b > a:
            pieces.append((a, b))
        pos = max(end, pos + 1)
    return pieces


def chunk_id(doc_id: str, ord_: int, text: str) -> str:
    return hashlib.sha1(f"{doc_id}:{ord_}:{text}".encode("utf-8")).hexdigest()[:12]


def chunk_document(doc_id: str, parsed: ParsedDoc, size: int = 800, overlap: int = 120) -> list[Chunk]:
    if size <= 0 or overlap < 0 or overlap >= size:
        raise ValueError("chunk size must be positive and overlap must be smaller than size")
    text = parsed.text
    units: list[tuple[int, int]] = []
    for s, e in sentence_spans(text):
        if e - s > size:
            units.extend(_hard_split(text, s, e, size))
        else:
            units.append((s, e))
    chunks: list[Chunk] = []
    n, i = len(units), 0
    while i < n:
        j = i
        while j < n and units[j][1] - units[i][0] <= size:
            j += 1
        j = max(j, i + 1)
        s, e = units[i][0], units[j - 1][1]
        ord_ = len(chunks)
        chunks.append(Chunk(chunk_id(doc_id, ord_, text[s:e]), doc_id, ord_, text[s:e], s, e, parsed.page_of(s)))
        if j >= n:
            break
        k = j
        while k - 1 > i and units[j - 1][1] - units[k - 1][0] <= overlap:
            k -= 1
        i = k
    return chunks
