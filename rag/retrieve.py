"""Feature 5: vehicle-aware retrieval. Detect which car the question is about, then search only its manuals.

Query side, before searching: a small car-term synonym list adds the manual's wording to the question
("check engine light" -> "malfunction indicator lamp", "tire pressure" -> "cold tire inflation pressure psi").
After searching, a re-rank: the top candidates by meaning are re-ordered by how many of the question's words
(and synonyms) they contain, so the page that actually says "tire pressure ... psi" beats a page that is only about tires.
"""
import re
from dataclasses import dataclass

from . import config


@dataclass
class Hit:
    text: str
    score: float      # cosine similarity, higher is better (the gate uses this)
    metadata: dict
    rank: float = 0.0  # re-rank score: cosine + keyword overlap (the order uses this)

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


# Feature 6b: owners' words -> manual words. Generic car vocabulary, matched as whole phrases in the question.
SYNONYMS = {
    "check engine light": "malfunction indicator lamp MIL warning light emission control",
    "check engine": "malfunction indicator lamp MIL",
    "engine light": "malfunction indicator lamp MIL",
    "tire pressure": "cold tire inflation pressure psi kPa tire and loading information label",
    "psi": "tire inflation pressure",
    "air pressure": "tire inflation pressure psi",
    "lane keeping": "Lane Keeping Assist LKA Lane Following Assist LFA lane departure",
    "lane keep": "Lane Keeping Assist LKA lane departure",
    "jump start": "jump starting booster battery jumper cables discharged battery",
    "dead battery": "jump starting discharged battery booster",
    "engine oil": "oil viscosity SAE grade recommended oil",
    "oil": "engine oil viscosity SAE",
    "oil capacity": "capacities engine oil with filter quarts liters",
    "fuel": "gasoline octane unleaded fuel requirements",
    "gas": "gasoline fuel octane",
    "key fob": "smart key remote electronic key transmitter battery",
    "flat tire": "spare tire jack lug nuts changing a flat tire",
    "change a tire": "spare tire jack lug nuts",
    "fuse box": "fuse panel fuse block fuses location",
    "cruise control": "cruise control SET RES switch",
    "towing capacity": "trailer towing maximum trailer weight",
    "tow": "towing trailer",
    "maintenance light": "maintenance reminder oil life reset",
    "oil life": "oil life monitor system reset",
    "child seat": "child restraint system LATCH lower anchors tether",
    "car seat": "child restraint system LATCH lower anchors",
    "wiper blade": "wiper blade replacement blade rubber",
    "coolant": "engine coolant reservoir level",
    "antifreeze": "engine coolant",
    "fold": "folding seatback",
    "bluetooth": "Bluetooth pairing hands-free phone",
    "pair my phone": "Bluetooth pairing device registration",
    "charge": "charging charge port",
    "ac": "air conditioning climate control",
    "a/c": "air conditioning climate control",
}

STOP = set("""a an the and or of to in on for with my my is are do does did how what which where when why who can i
you your it its at by be from that this should use need take type kind about into me we our""".split())


def _words(text):
    return {w[:-1] if len(w) > 4 and w.endswith("s") else w for w in re.findall(r"[a-z0-9][a-z0-9\-]*", text.lower())
            if w not in STOP and len(w) > 1}


def search_text(question, catalog=None):
    """What gets embedded: the question plus the manual's wording for any car terms it uses."""
    q = " " + " ".join(_norm(question).split()) + " "
    terms = [t for t in SYNONYMS if f" {_norm(t).strip()} " in q]
    terms = [t for t in terms if not any(t != o and f" {t} " in f" {o} " for o in terms)]  # keep the longest match
    return " ".join([question] + [SYNONYMS[t] for t in terms])


RERANK_WEIGHT = float(__import__("os").getenv("RERANK_WEIGHT", 0.25))
CANDIDATES = int(__import__("os").getenv("RERANK_CANDIDATES", 20))


def rerank(hits, query_text, k):
    """Order candidates by cosine + RERANK_WEIGHT x share of the query's words that appear in the chunk."""
    qw = _words(query_text)
    for h in hits:
        overlap = len(qw & _words(h.text)) / len(qw) if qw else 0.0
        h.rank = round(h.score + RERANK_WEIGHT * overlap, 4)
    return sorted(hits, key=lambda h: -h.rank)[:k]


def retrieve(question, collection, embedder, catalog, vehicle_ids=None, k=None):
    """Search the index. Vehicle named in the question wins; otherwise use the picker's choice; else all."""
    detected = detect_vehicle(question, catalog)
    ids = detected or (vehicle_ids or [])
    where = None
    if len(ids) == 1:
        where = {"manual_id": ids[0]}
    elif len(ids) > 1:
        where = {"manual_id": {"$in": ids}}
    k = k or config.TOP_K
    text = search_text(question, catalog) or question
    res = collection.query(query_embeddings=embedder.embed([text]), n_results=max(k, CANDIDATES),
                           where=where, include=["documents", "metadatas", "distances"])
    hits = [Hit(text=d, score=round(1 - dist, 3), metadata=md)
            for d, md, dist in zip(res["documents"][0], res["metadatas"][0], res["distances"][0])]
    return rerank(hits, text, k), detected


def best_score(hits) -> float:
    """The strongest cosine match among the hits (after re-ranking the top hit may not be the closest)."""
    return max((h.score for h in hits), default=0.0)


def passes_gate(hits, embedder_name) -> bool:
    """Feature 6: the relevance gate. Too weak a best match means we refuse instead of guessing."""
    return bool(hits) and best_score(hits) >= config.GATE_THRESHOLD.get(embedder_name, 0.3)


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


# Feature 7b: the second refusal check. Some questions mention the car and score well against the manual
# ("nearest Mazda dealer" scores 0.71) but no owner's manual answers them: money, buying advice, comparisons with
# other cars, places nearby, and things that aren't about operating the car. The similarity gate can't separate
# these, so they are caught by what they ask for. Claude is the third check: it refuses when the excerpts don't
# contain the answer.
OUT_OF_SCOPE = [
    ("price or value", r"\b(resale|trade[- ]?in|worth|depreciat\w*|(how much|what) (does|do|is|will) .{0,40}\b(cost|price)|price of|msrp)\b"),
    ("insurance or financing", r"\b(insurance|insure|premium|financ\w*|loan|interest rate|lease|leasing)\b"),
    ("buying advice", r"\b(should i (buy|get|lease)|buy or|worth buying|best (car|suv|truck))\b"),
    ("comparison with other cars", r"\b(more|less) reliable|\breliab\w*\b|\bbetter than\b|\bcompared? (to|with)\b|\bvs\.?\b|\bversus\b"),
    ("places nearby", r"\b(nearest|closest|near me|nearby|directions to)\b"),
    ("not about the car", r"\b(restaurant|weather|championship|formula 1|f1|world cup|super bowl|stock|recipe|movie)\b"),
]


def out_of_scope(question):
    """Return why an owner's manual can't answer this question (e.g. "price or value"), or None."""
    q = question.lower()
    for why, pattern in OUT_OF_SCOPE:
        if re.search(pattern, q):
            return why
    return None
