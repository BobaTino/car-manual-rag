"""Feature 1: download the owner's manuals listed in manuals.json (skips ones already on disk)."""
import urllib.request

from . import config
from .catalog import load_catalog

UA = "Mozilla/5.0 (car-manual-rag coursework downloader)"


def download_manual(manual, timeout=120, progress=None) -> str:
    """Download one manual PDF. Returns 'exists', 'ok', or an error message."""
    if manual.downloaded:
        return "exists"
    config.MANUALS_DIR.mkdir(parents=True, exist_ok=True)
    req = urllib.request.Request(manual.url, headers={"User-Agent": UA, "Accept": "application/pdf,*/*"})
    tmp = manual.pdf_path.with_suffix(".part")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as out:
            total = int(resp.headers.get("Content-Length") or 0)
            done = 0
            while chunk := resp.read(1 << 16):
                out.write(chunk)
                done += len(chunk)
                if progress and total:
                    progress(done / total)
        with open(tmp, "rb") as f:
            if f.read(5) != b"%PDF-":
                tmp.unlink(missing_ok=True)
                return "error: the server did not return a PDF (open the URL in a browser and save it manually)"
        tmp.replace(manual.pdf_path)
        return "ok"
    except Exception as e:  # network errors, 403s, timeouts
        tmp.unlink(missing_ok=True)
        return f"error: {e}"


def download_all(catalog=None, log=print):
    results = {}
    for m in catalog or load_catalog():
        status = download_manual(m)
        results[m.id] = status
        log(f"{m.label:<32} {status}")
    return results


if __name__ == "__main__":
    download_all()
