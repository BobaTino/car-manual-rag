"""Feature 4b: the ChromaDB vector store. One collection per embedder, so vector sizes never mix."""
import chromadb

from . import config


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
