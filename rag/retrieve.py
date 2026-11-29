"""Feature 5: vehicle-aware retrieval. Detect which car the question is about, then search only its manuals."""
import re
from dataclasses import dataclass

from . import config


@dataclass
class Hit:
    text: str
    score: float      # cosine similarity, higher is better
    metadata: dict

    @property
    def citation(self) -> str:
        m = self.metadata
        return f"{m['year']} {m['make']} {m['model']} {m['doc']}, p. {m['page']}"


def _norm(s):
    return re.sub(r"[^a-z0-9 ]", " ", s.lower().replace("-", " "))


def detect_vehicle(question, catalog) -> list:
    """Return the manual ids the question names (by model alias, make, and year), or [] if none."""
    q = f" {_norm(question)} "
    years = {int(y) for y in re.findall(r"\b(19[89]\d|20[0-4]\d)\b", question)}
    by_model = [m for m in catalog if any(f" {_norm(a)} " in q for a in m.aliases + [m.model])]
    matches = by_model or [m for m in catalog if f" {_norm(m.make)} " in q]
    if years and matches:
        exact = [m for m in matches if m.year in years]
        matches = exact or matches
    return [m.id for m in matches]


def retrieve(question, collection, embedder, catalog, vehicle_ids=None, k=None):
    """Search the index. Vehicle named in the question wins; otherwise use the picker's choice; else all."""
    detected = detect_vehicle(question, catalog)
    ids = detected or (vehicle_ids or [])
    where = None
    if len(ids) == 1:
        where = {"manual_id": ids[0]}
    elif len(ids) > 1:
        where = {"manual_id": {"$in": ids}}
    res = collection.query(query_embeddings=embedder.embed([question]), n_results=k or config.TOP_K,
                           where=where, include=["documents", "metadatas", "distances"])
    hits = [Hit(text=d, score=round(1 - dist, 3), metadata=md)
            for d, md, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]
    return hits, detected


def passes_gate(hits, embedder_name) -> bool:
    """Feature 6: the relevance gate. Too weak a best match means we refuse instead of guessing."""
    return bool(hits) and hits[0].score >= config.GATE_THRESHOLD.get(embedder_name, 0.3)


# Makes we recognise in a question. If a question names one we have no manual for (and no car in the
# library), the honest answer is "that car isn't in the library", not the closest passage from another car.
KNOWN_MAKES = ["acura", "audi", "bmw", "buick", "cadillac", "chevrolet", "chevy", "chrysler", "dodge", "fiat",
               "ford", "genesis", "gmc", "honda", "hyundai", "infiniti", "jaguar", "jeep", "kia", "land rover",
               "lexus", "lincoln", "mazda", "mercedes", "mini", "mitsubishi", "nissan", "porsche", "ram",
               "rivian", "subaru", "tesla", "toyota", "volkswagen", "vw", "volvo"]


def unlisted_vehicle(question, catalog):
    """Return the make the question names if it's a car we have no manual for, else None."""
    if detect_vehicle(question, catalog):
        return None
    q = f" {_norm(question)} "
    ours = {_norm(m.make) for m in catalog}
    ours |= {nick for full, nick in [("chevrolet", "chevy"), ("volkswagen", "vw")] if full in ours}
    for make in KNOWN_MAKES:
        if f" {make} " in q and make not in ours:
            return make
    return None
