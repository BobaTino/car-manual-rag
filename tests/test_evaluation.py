"""Evaluation harness, unlisted-car guard and the shipped test set (no internet, no API key)."""
import json

from rag import config
from rag.evaluate import TESTSET, load_testset, recommend, run, sweep
from rag.catalog import load_catalog
from rag.pipeline import ask
from rag.retrieve import detect_vehicle, unlisted_vehicle
from test_pipeline import setup  # noqa: F401  (reuse the two-manual fixture)

MINI = [
    {"id": "a1", "question": "What engine oil does the Civic use?", "answerable": True,
     "manual_id": "honda-civic-sedan-2020", "category": "fluids", "topic": ["oil"],
     "pages": [2], "answer_keywords": ["0W-20"]},
    {"id": "a2", "question": "What is the tire pressure on a 2019 Rogue?", "answerable": True,
     "manual_id": "nissan-rogue-2019", "category": "tires", "topic": ["pressure"],
     "pages": [], "answer_keywords": []},
    {"id": "u1", "question": "What is the resale value of a used sailboat?", "answerable": False,
     "manual_id": None, "category": "off-topic", "topic": [], "pages": [], "answer_keywords": []},
    {"id": "u2", "question": "What oil does a 2018 BMW X5 take?", "answerable": False,
     "manual_id": None, "category": "car-not-in-library", "topic": [], "pages": [], "answer_keywords": []},
]


def test_unlisted_car_is_refused_before_search(setup):
    cat, emb, col = setup
    assert unlisted_vehicle("What oil does a 2018 BMW X5 take?", cat) == "bmw"
    assert unlisted_vehicle("What oil does my Civic take?", cat) is None
    assert unlisted_vehicle("tire pressure on my Nissan", cat) is None
    out = ask("What oil does a 2018 BMW X5 take?", col, emb, cat, use_llm=False)
    assert out["mode"] == "refused-unlisted-car" and out["text"].startswith("I don't know")


def test_eval_scores_labeled_proxy_and_uncovered(setup):
    cat, emb, col = setup
    res = run(col, emb, cat, testset=MINI, use_llm=False, log=None, save=False)
    s, rows = res["summary"], {r["id"]: r for r in res["rows"]}
    assert rows["a1"]["labeled"] and rows["a1"]["citation_ok"] and rows["a1"]["answer_ok"]
    assert not rows["a2"]["labeled"] and rows["a2"]["hit_at_k"] and rows["a2"]["routed"]
    assert rows["u1"]["correct"] and rows["u2"]["correct"]
    assert s["citation_accuracy"] == 1.0 and s["correct_refusals"] == 1.0 and s["vehicle_routing"] == 1.0


def test_sweep_and_recommendation(setup):
    cat, emb, col = setup
    rows = run(col, emb, cat, testset=MINI, use_llm=False, log=None, save=False)["rows"]
    sw = sweep(rows)
    assert sw[0]["threshold"] == 0.0 and sw[-1]["threshold"] == 1.0
    assert sw[0]["false_refusals"] == 0           # threshold 0 never refuses an answerable question
    assert sw[-1]["correct_refusals"] == 2        # threshold 1 refuses everything uncovered
    best = recommend(sw)
    assert best["total_ok"] == max(s["total_ok"] for s in sw)
    assert config.GATE_THRESHOLD["hashing"] > 0


def test_shipped_testset_is_well_formed():
    rows = load_testset()
    cat = load_catalog()
    ids = {m.id for m in cat}
    assert len(rows) == 50 and len({r["id"] for r in rows}) == 50
    ans = [r for r in rows if r["answerable"]]
    assert len(ans) == 40 and all(r["manual_id"] in ids and r["topic"] for r in ans)
    assert {r["manual_id"] for r in ans} == ids   # every manual is covered
    # every answerable question names its car clearly enough to route to exactly that manual
    for r in ans:
        assert detect_vehicle(r["question"], cat) == [r["manual_id"]], r["question"]
    json.loads(TESTSET.read_text(encoding="utf-8"))
