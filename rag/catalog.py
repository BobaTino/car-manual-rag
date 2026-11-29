"""The manual catalog (manuals.json): which manuals exist and where to download them."""
import json
from dataclasses import dataclass, field
from pathlib import Path

from . import config


@dataclass
class Manual:
    id: str
    make: str
    model: str
    year: int
    doc: str
    url: str
    aliases: list = field(default_factory=list)
    note: str = ""

    @property
    def label(self) -> str:
        return f"{self.year} {self.make} {self.model}"

    @property
    def pdf_path(self) -> Path:
        return config.MANUALS_DIR / f"{self.id}.pdf"

    @property
    def downloaded(self) -> bool:
        return self.pdf_path.exists() and self.pdf_path.stat().st_size > 0


def load_catalog(path: Path = None) -> list:
    data = json.loads(Path(path or config.CATALOG_PATH).read_text(encoding="utf-8"))
    return [Manual(**m) for m in data]


def by_id(catalog) -> dict:
    return {m.id: m for m in catalog}
