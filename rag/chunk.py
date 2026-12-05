"""Feature 3: split pages into overlapping word windows and tag each chunk with citation metadata.

Chunks never cross a page boundary, so every chunk cites exactly one page. Index, table-of-contents and cover
pages are skipped: they repeat every keyword next to a page number, so they used to outrank the real answer.
"""
from dataclasses import dataclass

from . import config


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict  # manual_id, make, model, year, doc, page, section


def chunk_pages(manual, pages, size=None, overlap=None) -> list:
    size = size or config.CHUNK_WORDS
    overlap = overlap or config.CHUNK_OVERLAP
    step = max(1, size - overlap)
    chunks = []
    for p in pages:
        if getattr(p, "kind", "content") != "content":
            continue
        words = p.text.split()
        for n, start in enumerate(range(0, max(1, len(words) - overlap), step)):
            piece = " ".join(words[start:start + size])
            if len(piece.split()) < 8:  # skip near-empty fragments (page labels, figure captions)
                continue
            chunks.append(Chunk(
                id=f"{manual.id}:p{p.page}:c{n}",
                text=piece,
                metadata={
                    "manual_id": manual.id, "make": manual.make, "model": manual.model,
                    "year": manual.year, "doc": manual.doc, "page": p.page, "section": p.section,
                },
            ))
    return chunks
