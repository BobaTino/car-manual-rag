"""Feature 2: parse a PDF page by page with PyMuPDF, keeping page numbers and section titles.

Each page also gets a kind: "content", or "index" / "toc" / "cover" for pages that list keywords and page
numbers but don't answer anything. Chunking skips the non-content ones, so they can't outrank real answers.
"""
import re
from collections import Counter
from dataclasses import dataclass

import pymupdf as fitz  # PyMuPDF


@dataclass
class Page:
    page: int        # 1-based page number in the PDF (what a PDF viewer shows)
    section: str     # nearest bookmark/TOC title, "" if the PDF has none
    text: str
    kind: str = "content"   # content | index | toc | cover (only content pages are indexed)


def _section_map(doc) -> dict:
    """Map each page to the most specific TOC entry that starts on or before it."""
    toc = doc.get_toc(simple=True)  # [level, title, page]
    entries = sorted(((p, lvl, t.strip()) for lvl, t, p in toc if p > 0), key=lambda e: (e[0], e[1]))
    sections, current, i = {}, "", 0
    for page in range(1, doc.page_count + 1):
        while i < len(entries) and entries[i][0] <= page:
            current = entries[i][2]
            i += 1
        sections[page] = current
    return sections


def _boilerplate_lines(pages_lines, min_share=0.3) -> set:
    """Lines that repeat at the top or bottom of many pages are running headers/footers."""
    edge = Counter()
    for lines in pages_lines:
        for ln in set(lines[:2] + lines[-2:]):
            edge[re.sub(r"\d+", "#", ln)] += 1
    cutoff = max(3, int(len(pages_lines) * min_share))
    return {ln for ln, n in edge.items() if n >= cutoff}


DOT_LEADER = re.compile(r"(?:\.\s?){4,}")   # "Glove Box . . . . 89" or "Smart key.......4-7"


def page_kind(text, section, page, page_count) -> str:
    """Classify a page. Index and table-of-contents pages are full of dot leaders; covers are near-empty."""
    if re.match(r"(alphabetical\s+)?index\b", section.strip(), re.I):
        return "index"
    if len(DOT_LEADER.findall(text)) >= 8:
        return "toc"
    edge = page <= 2 or page > page_count - 2
    if page_count >= 20 and edge and len(text.split()) < 60:
        return "cover"
    return "content"


def parse_pdf(path) -> list:
    doc = fitz.open(path)
    sections = _section_map(doc)
    raw = []
    for pg in doc:
        lines = [ln.strip() for ln in pg.get_text("text").splitlines() if ln.strip()]
        raw.append(lines)
    boiler = _boilerplate_lines(raw)
    pages = []
    for i, lines in enumerate(raw, start=1):
        kept = [ln for ln in lines if re.sub(r"\d+", "#", ln) not in boiler and not re.fullmatch(r"[\d\-–\s]+", ln)]
        text = re.sub(r"\s+", " ", " ".join(kept)).strip()
        if text:
            sec = sections.get(i, "")
            pages.append(Page(page=i, section=sec, text=text, kind=page_kind(text, sec, i, len(raw))))
    doc.close()
    return pages
