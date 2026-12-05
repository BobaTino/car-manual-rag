"""Car Manual Q&A Assistant: retrieval-augmented answers from owner's manuals, with page citations."""

# ChromaDB needs sqlite3 >= 3.35. Some Linux web hosts (Streamlit Community Cloud) ship an older one, so use the
# bundled pysqlite3 when it is installed. Harmless elsewhere: on Windows and macOS it isn't installed.
try:
    import sys

    import pysqlite3
    sys.modules["sqlite3"] = pysqlite3
except ImportError:
    pass
