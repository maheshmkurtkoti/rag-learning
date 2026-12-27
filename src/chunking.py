"""Paragraph-aware document chunking for RAG."""

import re
from pathlib import Path


def split_paragraphs(text: str) -> list[str]:
    """Split text into non-empty paragraphs."""

    return [
        paragraph.strip()
        for paragraph in re.split(r"\n\s*\n", text)
        if paragraph.strip()
    ]


def split_long_paragraph(
    paragraph: str,
    max_words: int,
) -> list[str]:
    """Split a long paragraph into word-limited segments."""

    words = paragraph.split()

    return [
        " ".join(words[i:i + max_words])
        for i in range(0, len(words), max_words)
    ]


def chunk_document(
    text: str,
    source: str,
    max_words: int = 100,
) -> list[dict]:
    """
    Create paragraph-aware chunks with source metadata.

    Args:
        text: Document content.
        source: Original document filename.
        max_words: Maximum words per chunk.

    Returns:
        List of chunk dictionaries.
    """

    if max_words <= 0:
        raise ValueError("max_words must be greater than zero")

    paragraphs = split_paragraphs(text)

    chunks = []
    current_paragraphs = []
    current_word_count = 0

    def save_chunk():
        nonlocal current_paragraphs, current_word_count

        if not current_paragraphs:
            return

        chunk_text = "\n\n".join(current_paragraphs)

        chunks.append({
            "chunk_id": len(chunks),
            "source": source,
            "text": chunk_text,
            "word_count": len(chunk_text.split()),
        })

        current_paragraphs = []
        current_word_count = 0

    for paragraph in paragraphs:
        paragraph_words = len(paragraph.split())

        # Handle paragraphs exceeding the word limit.
        if paragraph_words > max_words:
            save_chunk()

            for segment in split_long_paragraph(
                paragraph,
                max_words,
            ):
                chunks.append({
                    "chunk_id": len(chunks),
                    "source": source,
                    "text": segment,
                    "word_count": len(segment.split()),
                })

            continue

        # Save current chunk if adding the paragraph
        # would exceed the limit.
        if current_word_count + paragraph_words > max_words:
            save_chunk()

        current_paragraphs.append(paragraph)
        current_word_count += paragraph_words

    save_chunk()

    return chunks


def chunk_file(
    file_path: str,
    max_words: int = 100,
) -> list[dict]:
    """Read a UTF-8 text file and create chunks."""

    path = Path(file_path)

    text = path.read_text(encoding="utf-8")

    return chunk_document(
        text=text,
        source=path.name,
        max_words=max_words,
    )