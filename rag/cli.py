"""Command line:
  python -m rag.cli download | ingest [--force] | stats
  python -m rag.cli ask "question" [--no-llm]
  python -m rag.cli eval [--llm] [--k 5] [--threshold 0.35]     run the 50-question test set
  python -m rag.cli label [--all]                               add true pages + answers to the test set
"""
import argparse

from . import config
from .catalog import load_catalog
from .download import download_all
from .embed import get_embedder
from .ingest import ingest_all
from .pipeline import ask
from .retrieve import retrieve
from .store import get_collection, indexed_counts


def label(emb, col, cat, redo=False):
    """Human in the loop: for each answerable question, show the top chunks and record the right page(s)."""
    from .evaluate import is_labeled, load_testset, save_testset
    rows = load_testset()
    todo = [q for q in rows if q["answerable"] and (redo or not is_labeled(q))]
    print(f"{len(todo)} questions to label. For each: type the numbers of the chunks that answer it (e.g. 1 3),\n"
          "or 'p 123' for a PDF page you found yourself, 's' to skip, 'q' to quit.\n")
    for q in todo:
        hits, _ = retrieve(q["question"], col, emb, cat, vehicle_ids=[q["manual_id"]], k=5)
        hits = [h for h in hits if h.metadata["manual_id"] == q["manual_id"]]
        print("=" * 100 + f"\n{q['id']}  {q['question']}\n")
        for i, h in enumerate(hits, 1):
            print(f"[{i}] {h.citation} · score {h.score:.2f}\n    {h.text[:350]}\n")
        ans = input("Chunks / p N / s / q > ").strip().lower()
        if ans == "q":
            break
        if ans in ("", "s"):
            continue
        if ans.startswith("p"):
            pages = [int(x) for x in ans[1:].replace(",", " ").split() if x.isdigit()]
        else:
            pages = [hits[int(x) - 1].metadata["page"] for x in ans.replace(",", " ").split()
                     if x.isdigit() and 0 < int(x) <= len(hits)]
        kw = input("Answer keyword(s) a correct answer must contain, comma-separated (e.g. 0W-20) > ").strip()
        q["pages"] = sorted(set(pages))
        q["answer_keywords"] = [k.strip() for k in kw.split(",") if k.strip()]
        save_testset(rows)  # save after every question so nothing is lost
        print(f"saved: pages {q['pages']}, keywords {q['answer_keywords']}\n")
    print(f"{sum(is_labeled(q) for q in rows if q['answerable'])} of "
          f"{sum(q['answerable'] for q in rows)} answerable questions labeled.")


def main():
    ap = argparse.ArgumentParser(prog="python -m rag.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download")
    ing = sub.add_parser("ingest")
    ing.add_argument("--force", action="store_true")
    sub.add_parser("stats")
    a_ask = sub.add_parser("ask")
    a_ask.add_argument("question")
    a_ask.add_argument("--no-llm", action="store_true")
    ev = sub.add_parser("eval")
    ev.add_argument("--llm", action="store_true", help="write answers with Claude (costs API calls)")
    ev.add_argument("--k", type=int, default=None)
    ev.add_argument("--threshold", type=float, default=None)
    lb = sub.add_parser("label")
    lb.add_argument("--all", action="store_true", help="re-label questions that already have labels")
    a = ap.parse_args()

    if a.cmd == "download":
        download_all()
    elif a.cmd == "ingest":
        ingest_all(force=a.force)
    elif a.cmd == "stats":
        emb = get_embedder()
        counts = indexed_counts(get_collection(emb))
        for m in load_catalog():
            print(f"{m.label:<32} downloaded={'yes' if m.downloaded else 'no ':<3}  chunks={counts.get(m.id, 0)}")
        print(f"embedder={emb.name}  total chunks={sum(counts.values())}")
    elif a.cmd == "ask":
        emb = get_embedder()
        out = ask(a.question, get_collection(emb), emb, load_catalog(), use_llm=not a.no_llm)
        print(f"vehicle detected: {out['detected'] or 'none (searched all manuals)'}  best score: {out['gate_score']}")
        print(f"\n{out['text']}\n")
        for n, h in out["cited"]:
            print(f"  [{n}] {h.citation}")
    elif a.cmd == "eval":
        from .evaluate import format_summary, run
        emb = get_embedder()
        if a.threshold is not None:
            config.GATE_THRESHOLD[emb.name] = a.threshold
        res = run(get_collection(emb), emb, load_catalog(), use_llm=a.llm, k=a.k)
        print("\n" + format_summary(res["summary"]))
        print("Saved evaluation/results/latest.json and latest.csv")
    elif a.cmd == "label":
        emb = get_embedder()
        label(emb, get_collection(emb), load_catalog(), redo=a.all)


if __name__ == "__main__":
    main()
