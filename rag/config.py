"""Settings in one place. Every value can be overridden with an environment variable (or a .env file)."""
import os
from pathlib import Path

try:  # optional: load .env if python-dotenv is installed
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = Path(os.getenv("CATALOG_PATH", ROOT / "manuals.json"))
MANUALS_DIR = Path(os.getenv("MANUALS_DIR", ROOT / "data" / "manuals"))
CHROMA_DIR = Path(os.getenv("CHROMA_DIR", ROOT / "data" / "chroma"))

# "minilm" = sentence-transformers all-MiniLM-L6-v2 (the real thing).
# "hashing" = a small offline fallback used in tests or when the model can't be downloaded.
EMBEDDER = os.getenv("EMBEDDER", "minilm")

CHUNK_WORDS = int(os.getenv("CHUNK_WORDS", 180))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 40))
TOP_K = int(os.getenv("TOP_K", 5))

# Relevance gate: if the best match scores below this, answer "I don't know".
# Cosine similarity; tune it on the test set. Defaults differ per embedder.
GATE_THRESHOLD = {"minilm": 0.35, "hashing": 0.12}
if os.getenv("GATE_THRESHOLD"):
    GATE_THRESHOLD = {k: float(os.environ["GATE_THRESHOLD"]) for k in GATE_THRESHOLD}

CLAUDE_MODEL = os.getenv("CLAUDE_MODEL", "claude-opus-5-5")
