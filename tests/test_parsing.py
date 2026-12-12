import pytest

from citedrag.parsing import (
    InvalidUpload,
    chunk_document,
    normalise,
    parse_document,
    safe_name,
    validate_upload,
)
from citedrag.testing import make_pdf


def doc(text: str):
    return parse_document("a.txt", text.encode("utf-8"))


def check_invariants(parsed, chunks, size):
    for c in chunks:
        assert c.text, "empty chunk"
        assert len(c.text) <= size
        assert parsed.text[c.char_start : c.char_end] == c.text


def test_normalise_crlf_nfc_and_offsets():
    n = normalise("a\r\nb\rcéd")
    assert n.text == "a\nb\ncéd"
    assert len(n.offsets) == len(n.text)
    assert n.offsets[0] == 0 and n.offsets[2] == 3  # 'b' sits at original index 3
    assert n.to_original(len(n.text)) == n.original_length


def test_offset_roundtrip_ids_and_boundaries():
    text = " ".join(f"Sentence number {i} is here." for i in range(200))
    parsed = doc(text)
    chunks = chunk_document("d1", parsed, size=200, overlap=40)
    again = chunk_document("d1", parsed, size=200, overlap=40)
    assert [c.id for c in chunks] == [c.id for c in again]
    assert len(chunks) > 5
    check_invariants(parsed, chunks, 200)
    for c in chunks:
        assert c.text.endswith(".") and c.text.startswith("Sentence")  # never mid-sentence
    for prev, nxt in zip(chunks, chunks[1:]):
        assert nxt.char_start < prev.char_end  # overlap exists
        assert prev.char_end - nxt.char_start <= 40
    assert [c.ord for c in chunks] == list(range(len(chunks)))


def test_chunk_id_depends_on_doc_ord_and_text():
    parsed = doc("One sentence here. Another sentence there.")
    a = chunk_document("d1", parsed, 20, 0)
    b = chunk_document("d2", parsed, 20, 0)
    assert a[0].id != b[0].id and len(a[0].id) == 12


def test_crlf_and_unicode_input():
    parsed = doc("Café is open.\r\nIt serves tea.\r\n")
    assert "\r" not in parsed.text and "café" in parsed.text.lower()
    chunks = chunk_document("d", parsed, 800, 120)
    check_invariants(parsed, chunks, 800)


def test_single_50k_char_line():
    parsed = doc("x" * 50_000)
    chunks = chunk_document("d", parsed, 800, 120)
    check_invariants(parsed, chunks, 800)
    assert "".join(c.text for c in chunks) == "x" * 50_000


def test_no_sentence_punctuation_is_hard_split_at_spaces():
    parsed = doc("word " * 1000)
    chunks = chunk_document("d", parsed, 800, 120)
    check_invariants(parsed, chunks, 800)
    assert len(chunks) > 1


@pytest.mark.parametrize("data", [b"", b"   \n\t  \n"])
def test_empty_and_whitespace_files_give_zero_chunks(data):
    assert chunk_document("d", parse_document("a.txt", data), 800, 120) == []


def test_invalid_chunk_params():
    with pytest.raises(ValueError):
        chunk_document("d", doc("hello there."), 100, 100)


def test_upload_limits_and_allowlist():
    with pytest.raises(InvalidUpload):
        validate_upload("a.txt", b"x" * (10 * 1024 * 1024 + 1))
    with pytest.raises(InvalidUpload):
        validate_upload("evil.exe", b"x")
    with pytest.raises(InvalidUpload):
        validate_upload("noext", b"x")
    assert validate_upload("ok.MD", b"x") == "ok.md"


def test_safe_name_blocks_traversal():
    assert safe_name("../../x.txt") == "x.txt"
    assert safe_name("a\\b\\c.md") == "c.md"
    assert safe_name("") == "upload"


def test_pdf_pages_and_whitespace_only_page():
    pdf = make_pdf(["First page about FAISS. It is exact.", "   ", "Third page text."])
    parsed = parse_document("f.pdf", pdf)
    assert parsed.is_pdf
    assert "First page about FAISS" in parsed.text and "Third page text" in parsed.text
    assert [p for _, p in parsed.page_starts] == [1, 3]
    assert parsed.page_of(parsed.text.index("Third")) == 3
    chunks = chunk_document("d", parsed, 800, 120)
    assert chunks and chunks[0].page == 1
    check_invariants(parsed, chunks, 800)


def test_corrupt_pdf_is_invalid_upload():
    with pytest.raises(InvalidUpload):
        parse_document("x.pdf", b"%PDF-1.4 this is not really a pdf")
