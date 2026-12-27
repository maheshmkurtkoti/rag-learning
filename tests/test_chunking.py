import pytest

from src.chunking import chunk_document, split_paragraphs


def test_empty_document():
    assert chunk_document("", "empty.txt") == []


def test_paragraph_splitting():
    text = "First paragraph.\n\nSecond paragraph."

    paragraphs = split_paragraphs(text)

    assert paragraphs == [
        "First paragraph.",
        "Second paragraph.",
    ]


def test_preserves_paragraph_boundaries():
    text = (
        "Radar measures distance.\n\n"
        "Camera detects objects."
    )

    chunks = chunk_document(
        text,
        source="adas.txt",
        max_words=20,
    )

    assert len(chunks) == 1
    assert "\n\n" in chunks[0]["text"]


def test_chunk_word_limit():
    text = (
        "Radar measures distance and velocity.\n\n"
        "Camera detects nearby vehicles and pedestrians."
    )

    chunks = chunk_document(
        text,
        source="adas.txt",
        max_words=6,
    )

    assert all(chunk["word_count"] <= 6 for chunk in chunks)


def test_long_paragraph():
    text = " ".join(["radar"] * 250)

    chunks = chunk_document(
        text,
        source="adas.txt",
        max_words=100,
    )

    assert len(chunks) == 3

    assert [
        chunk["word_count"] for chunk in chunks
    ] == [100, 100, 50]


def test_metadata():
    chunks = chunk_document(
        "Radar measures range rate.",
        source="adas_overview.txt",
    )

    assert chunks[0] == {
        "chunk_id": 0,
        "source": "adas_overview.txt",
        "text": "Radar measures range rate.",
        "word_count": 4,
    }


def test_invalid_max_words():
    with pytest.raises(ValueError):
        chunk_document(
            "Some text",
            source="test.txt",
            max_words=0,
        )