"""Feature 4b: the ChromaDB vector store. One collection per embedder, so vector sizes never mix."""
import chromadb

from . import config


def reset_clients():
    """Forget ChromaDB's per-folder client cache, so the next client re-reads the index from disk.

    Needed when the index files are replaced under a running app (e.g. a redeploy that pulls a rebuilt
    data/chroma): the old cached client still points at the old collection id and fails with NotFoundError.
    """
    from chromadb.api.client import SharedSystemClient
    SharedSystemClient.clear_system_cache()


def collection_id_on_disk(embedder, path=None):
    """The id the index folder holds for this embedder's collection, read straight from the file (None if absent).

    Comparing it with an open collection's id tells a running app that data/chroma was replaced under it.
    """
    import sqlite3
    db = (path or config.CHROMA_DIR) / "chroma.sqlite3"
    if not db.exists():
        return None
    try:
        with sqlite3.connect(f"file:{db}?mode=ro", uri=True) as con:
            row = con.execute("SELECT id FROM collections WHERE name = ?", (f"manuals_{embedder.name}",)).fetchone()
        return row[0] if row else None
    except Exception:
        return None


def get_collection(embedder, path=None):
    client = chromadb.PersistentClient(path=str(path or config.CHROMA_DIR))
    return client.get_or_create_collection(
        name=f"manuals_{embedder.name}", metadata={"hnsw:space": "cosine"})


def add_chunks(collection, embedder, chunks, batch=256, progress=None):
    for i in range(0, len(chunks), batch):
        part = chunks[i:i + batch]
        texts = [c.text for c in part]
        collection.upsert(ids=[c.id for c in part], documents=texts,
                          metadatas=[c.metadata for c in part], embeddings=embedder.embed(texts))
        if progress:
            progress(min(1.0, (i + batch) / len(chunks)))


def indexed_counts(collection) -> dict:
    """How many chunks each manual has in the index."""
    counts = {}
    got = collection.get(include=["metadatas"])
    for md in got["metadatas"]:
        counts[md["manual_id"]] = counts.get(md["manual_id"], 0) + 1
    return counts


def delete_manual(collection, manual_id):
    collection.delete(where={"manual_id": manual_id})
