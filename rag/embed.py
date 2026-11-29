"""Feature 4a: turn text into vectors. One interface, two implementations."""
import numpy as np

from . import config


class MiniLMEmbedder:
    """all-MiniLM-L6-v2 via sentence-transformers: free, local, 384-dimensional."""
    name = "minilm"

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

    def embed(self, texts):
        return self.model.encode(list(texts), batch_size=64, normalize_embeddings=True,
                                 show_progress_bar=False).tolist()


class HashingEmbedder:
    """Offline fallback: hashed word and bigram counts (keyword-style, no download needed)."""
    name = "hashing"

    def __init__(self, dim=4096):
        from sklearn.feature_extraction.text import HashingVectorizer
        self.vec = HashingVectorizer(n_features=dim, ngram_range=(1, 2), stop_words="english",
                                     alternate_sign=False, norm="l2")

    def embed(self, texts):
        return np.asarray(self.vec.transform(list(texts)).todense()).tolist()


_cache = {}


def get_embedder(name=None):
    """Return the configured embedder; fall back to hashing if MiniLM can't load."""
    name = name or config.EMBEDDER
    if name not in _cache:
        if name == "minilm":
            try:
                _cache[name] = MiniLMEmbedder()
            except Exception as e:  # not installed, or the model download is blocked
                print(f"[embed] MiniLM unavailable ({e}); using the hashing fallback")
                _cache[name] = get_embedder("hashing")
        else:
            _cache[name] = HashingEmbedder()
    return _cache[name]
