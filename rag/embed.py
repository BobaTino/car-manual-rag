"""Feature 4a: turn text into vectors. One interface, two implementations."""
import numpy as np

from . import config


class MiniLMEmbedder:
    """all-MiniLM-L6-v2: free, local, 384-dimensional, normalized vectors.

    Uses sentence-transformers (PyTorch) when it is installed, as on a laptop. Otherwise it runs the same
    model through ChromaDB's built-in ONNX copy, which needs no PyTorch and fits on a small web host.
    """
    name = "minilm"

    def __init__(self):
        try:
            from sentence_transformers import SentenceTransformer
            model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
            self.runtime = "pytorch"
            self._embed = lambda texts: model.encode(texts, batch_size=64, normalize_embeddings=True,
                                                     show_progress_bar=False).tolist()
        except ImportError:
            from chromadb.utils.embedding_functions import ONNXMiniLM_L6_V2
            model = ONNXMiniLM_L6_V2()
            self.runtime = "onnx"
            self._embed = lambda texts: [list(map(float, v)) for v in model(texts)]

    def embed(self, texts):
        return self._embed(list(texts))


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
