"""Feature 8: evaluation on the 50-question test set (evaluation/testset.json).

Measures the three targets from the proposal, plus two diagnostics:
  * answer accuracy      answerable questions whose answer contains a labeled keyword   (target >= 80%)
  * citation accuracy    answerable questions whose first citation is a labeled page    (target >= 80%)
  * correct refusals     uncovered questions answered "I don't know"                    (target >= 90%)
  * vehicle routing      answerable questions searched in exactly the right manual
  * retrieval hit@k      a labeled page (or, before labeling, a topic keyword) in the top k

Then it sweeps the "I don't know" threshold over the stored best-match scores (no re-querying)
and recommends the value that gets the most questions right.

Answer and citation accuracy need labels (pages + answer_keywords). Until a question is labeled,
it's scored with a proxy (topic keyword in a retrieved chunk from the right manual) and reported
separately, so the numbers never pretend to be more than they are. Label with:  python -m rag.cli label
"""
import csv
import json
import time
from pathlib import Path

from . import config
from .answer import IDK
from .pipeline import ask

TESTSET = config.ROOT / "evaluation" / "testset.json"
RESULTS_DIR = config.ROOT / "evaluation" / "results"
TARGETS = {"answer_accuracy": 0.80, "citation_accuracy": 0.80, "correct_refusals": 0.90}


def load_testset(path=None) -> list:
    return json.loads(Path(path or TESTSET).read_text(encoding="utf-8"))


def save_testset(rows, path=None):
    Path(path or TESTSET).write_text("[\n" + ",\n".join("  " + json.dumps(r) for r in rows) + "\n]\n",
                                     encoding="utf-8")


def is_labeled(q) -> bool:
    return bool(q.get("pages")) and bool(q.get("answer_keywords"))


def _refused(out) -> bool:
    return out["mode"].startswith("refused") or out["text"].startswith("I don't know")


def _has(text, words) -> bool:
    t = text.lower()
    return any(w.lower() in t for w in words)


def score_question(q, out) -> dict:
    """Score one question given the pipeline's output (before the threshold sweep)."""
    hits = out["hits"]
    right_manual = [h for h in hits if h.metadata["manual_id"] == q.get("manual_id")]
    row = {"id": q["id"], "question": q["question"], "answerable": q["answerable"], "category": q["category"],
           "labeled": is_labeled(q), "mode": out["mode"], "refused": _refused(out),
           "best_score": max((h.score for h in hits), default=0.0), "detected": ",".join(out.get("detected", [])),
           "top_citation": hits[0].citation if hits else "", "answer": out["text"]}
    if not q["answerable"]:
        row["correct"] = row["refused"]
        return row
    row["routed"] = out.get("detected") == [q["manual_id"]]
    if row["labeled"]:
        pages = set(q["pages"])
        row["hit_at_k"] = any(h.metadata["page"] in pages for h in right_manual)
        row["top1_page_ok"] = bool(hits) and hits[0].metadata["manual_id"] == q["manual_id"] \
            and hits[0].metadata["page"] in pages
        cited = [h for _, h in out["cited"]]
        row["citation_ok"] = bool(cited) and cited[0].metadata["manual_id"] == q["manual_id"] \
            and cited[0].metadata["page"] in pages
        row["answer_ok"] = not row["refused"] and _has(out["text"], q["answer_keywords"])
    else:  # proxy until labeled: a chunk from the right manual mentions the topic
        row["hit_at_k"] = any(_has(h.text, q["topic"]) for h in right_manual)
        row["top1_page_ok"] = bool(right_manual) and hits[0] is right_manual[0] and _has(hits[0].text, q["topic"])
        row["citation_ok"] = row["answer_ok"] = None
    row["correct"] = not row["refused"] and bool(row["hit_at_k"])
    return row


def _rate(vals):
    vals = [v for v in vals if v is not None]
    return round(sum(map(bool, vals)) / len(vals), 3) if vals else None


def sweep(rows, lo=0.0, hi=1.0, step=0.01) -> list:
    """Replay the gate at each threshold using the stored best scores.

    An answerable question counts as right if it passes the gate and its top-k had the answer;
    an uncovered one counts as right if it's refused (by the gate, the unlisted-car check, or Claude).
    """
    out, t = [], lo
    ans = [r for r in rows if r["answerable"]]
    unc = [r for r in rows if not r["answerable"]]
    while t <= hi + 1e-9:
        def refused_at(r):
            return r["mode"] in ("refused-unlisted-car", "refused-out-of-scope", "refused-by-llm") \
                or r["best_score"] < t
        a_ok = sum(1 for r in ans if not refused_at(r) and r["hit_at_k"])
        false_ref = sum(1 for r in ans if refused_at(r))
        u_ok = sum(1 for r in unc if refused_at(r))
        out.append({"threshold": round(t, 2), "answerable_ok": a_ok, "false_refusals": false_ref,
                    "correct_refusals": u_ok, "total_ok": a_ok + u_ok,
                    "refusal_rate_uncovered": round(u_ok / len(unc), 3) if unc else None,
                    "false_refusal_rate": round(false_ref / len(ans), 3) if ans else None})
        t += step
    return out


def recommend(sweep_rows):
    """Most questions right; ties go to the lowest threshold (refuse as little as possible)."""
    return max(sweep_rows, key=lambda s: (s["total_ok"], -s["threshold"]))


def run(collection, embedder, catalog, testset=None, use_llm=False, k=None, log=print, save=True) -> dict:
    testset = testset or load_testset()
    threshold = config.GATE_THRESHOLD.get(embedder.name, 0.3)
    t0, rows = time.time(), []
    for i, q in enumerate(testset, 1):
        out = ask(q["question"], collection, embedder, catalog, use_llm=use_llm, k=k)
        rows.append(score_question(q, out))
        if log:
            r = rows[-1]
            log(f"[{i:>2}/{len(testset)}] {'ok ' if r['correct'] else 'MISS'} {r['best_score']:.2f} {q['question']}")
    ans = [r for r in rows if r["answerable"]]
    lab = [r for r in ans if r["labeled"]]
    unc = [r for r in rows if not r["answerable"]]
    sw = sweep(rows)
    best = recommend(sw)
    summary = {
        "when": time.strftime("%Y-%m-%d %H:%M"), "embedder": embedder.name, "llm": use_llm,
        "k": k or config.TOP_K, "threshold": threshold, "questions": len(rows),
        "answerable": len(ans), "uncovered": len(unc), "labeled": len(lab), "seconds": round(time.time() - t0, 1),
        "answer_accuracy": _rate(r["answer_ok"] for r in lab),
        "citation_accuracy": _rate(r["citation_ok"] for r in lab),
        "correct_refusals": _rate(r["refused"] for r in unc),
        "false_refusals": _rate(r["refused"] for r in ans),
        "vehicle_routing": _rate(r["routed"] for r in ans),
        "retrieval_hit_at_k": _rate(r["hit_at_k"] for r in ans),
        "top1_page": _rate(r["top1_page_ok"] for r in ans),
        "recommended_threshold": best["threshold"], "at_recommended": best,
        "targets": TARGETS,
    }
    result = {"summary": summary, "rows": rows, "sweep": sw}
    if save:
        RESULTS_DIR.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d-%H%M%S")
        for name in (f"run-{stamp}.json", "latest.json"):
            (RESULTS_DIR / name).write_text(json.dumps(result, indent=1, default=str), encoding="utf-8")
        with open(RESULTS_DIR / "latest.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
            w.writeheader()
            w.writerows(rows)
    return result


def format_summary(s) -> str:
    def pct(v):
        return "n/a" if v is None else f"{v:.0%}"
    lines = [f"{s['questions']} questions ({s['answerable']} answerable, {s['uncovered']} uncovered), "
             f"{s['labeled']} labeled · embedder={s['embedder']} · k={s['k']} · threshold={s['threshold']:.2f} · "
             f"LLM={'on' if s['llm'] else 'off'} · {s['seconds']}s"]
    for key, label in [("answer_accuracy", "Answer accuracy"), ("citation_accuracy", "Citation accuracy"),
                       ("correct_refusals", "Correct refusals")]:
        tgt = s["targets"][key]
        v = s[key]
        flag = "" if v is None else ("  ✓ meets target" if v >= tgt else "  ✗ below target")
        lines.append(f"  {label:<20} {pct(v):>5}   (target ≥ {tgt:.0%}){flag}")
    lines += [f"  {'False refusals':<20} {pct(s['false_refusals']):>5}",
              f"  {'Vehicle routing':<20} {pct(s['vehicle_routing']):>5}",
              f"  {'Retrieval hit@k':<20} {pct(s['retrieval_hit_at_k']):>5}",
              f"  {'Top-1 page':<20} {pct(s['top1_page']):>5}",
              f"Recommended threshold: {s['recommended_threshold']:.2f} "
              f"({s['at_recommended']['total_ok']}/{s['questions']} right at that value)"]
    if s["labeled"] < s["answerable"]:
        lines.append(f"Note: {s['answerable'] - s['labeled']} answerable questions are unlabeled; their retrieval is "
                     "scored by topic keyword. Run `python -m rag.cli label` to add pages and answers.")
    return "\n".join(lines)
