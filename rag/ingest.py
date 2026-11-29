"""Offline pipeline: PDF -> pages -> chunks -> embeddings -> ChromaDB."""
import time

from .catalog import load_catalog
from .chunk import chunk_pages
from .embed import get_embedder
from .parse import parse_pdf
from .store import add_chunks, delete_manual, get_collection, indexed_counts


def ingest_manual(manual, collection, embedder, progress=None) -> dict:
    t0 = time.time()
    pages = parse_pdf(manual.pdf_path)
    chunks = chunk_pages(manual, pages)
    delete_manual(collection, manual.id)  # re-ingesting replaces old chunks
    add_chunks(collection, embedder, chunks, progress=progress)
    return {"manual": manual.label, "pages": len(pages), "chunks": len(chunks),
            "seconds": round(time.time() - t0, 1)}


def ingest_all(catalog=None, force=False, log=print):
    embedder = get_embedder()
    col = get_collection(embedder)
    done = indexed_counts(col)
    stats = []
    for m in catalog or load_catalog():
        if not m.downloaded:
            log(f"{m.label:<32} skipped (not downloaded)")
            continue
        if m.id in done and not force:
            log(f"{m.label:<32} already indexed ({done[m.id]} chunks)")
            continue
        s = ingest_manual(m, col, embedder)
        stats.append(s)
        log(f"{m.label:<32} {s['pages']} pages -> {s['chunks']} chunks in {s['seconds']}s")
    return stats


if __name__ == "__main__":
    ingest_all()
