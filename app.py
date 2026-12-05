"""Car Manual Q&A Assistant: Streamlit app. Run with:  streamlit run app.py"""
import hmac
import os

import pandas as pd
import pymupdf as fitz
import streamlit as st

from rag import config
from rag.catalog import by_id, load_catalog
from rag.chunk import chunk_pages
from rag.download import download_manual
from rag.embed import get_embedder
from rag.ingest import ingest_manual
from rag.parse import parse_pdf
from rag.pipeline import ask
from rag.store import collection_id_on_disk, reset_clients, get_collection, indexed_counts

st.set_page_config(page_title="Car Manual Q&A", page_icon="🚗", layout="wide")

# Optional password for the hosted site (APP_PASSWORD in .env or Streamlit secrets). Unset = open, as on a laptop.
_password = os.getenv("APP_PASSWORD")
if _password and not st.session_state.get("unlocked"):
    st.title("🚗 Car Manual Q&A")
    typed = st.text_input("Password", type="password")
    if typed and hmac.compare_digest(typed, _password):
        st.session_state.unlocked = True
        st.rerun()
    elif typed:
        st.error("Wrong password.")
    st.stop()


@st.cache_resource(show_spinner="Loading the embedding model...")
def resources():
    emb = get_embedder()
    return emb, get_collection(emb)


@st.cache_data(show_spinner=False)
def page_count(path, mtime):
    with fitz.open(path) as d:
        return d.page_count


@st.cache_data(show_spinner=False)
def parsed(path, mtime):
    return parse_pdf(path)


@st.cache_data(show_spinner=False, max_entries=32)
def page_png(path, page, mtime):
    with fitz.open(path) as d:
        return d[page - 1].get_pixmap(dpi=80).tobytes("png")


catalog = load_catalog()
manuals = by_id(catalog)
emb, col = resources()
# A redeploy can replace data/chroma under the running app. The cached client then points at the old collection
# (NotFoundError, or stale answers), so reopen the index once when the id on disk no longer matches.
on_disk = collection_id_on_disk(emb)
try:
    if on_disk and on_disk != str(col.id):
        raise LookupError("index replaced on disk")
    counts = indexed_counts(col)
except Exception as e:
    if type(e).__name__ not in ("NotFoundError", "LookupError") or st.session_state.get("_index_reopened"):
        raise
    st.session_state._index_reopened = True
    st.cache_resource.clear()
    reset_clients()
    st.rerun()
st.session_state.pop("_index_reopened", None)

# ---------------- sidebar ----------------
with st.sidebar:
    st.title("🚗 Car Manual Q&A")
    st.caption("Grounded · Cited · Honest")
    indexed = [m for m in catalog if counts.get(m.id)]
    choice = st.selectbox("Vehicle", ["Auto-detect from question"] + [m.label for m in indexed],
                          help="A car named in the question always wins over this picker.")
    picked_ids = [m.id for m in indexed if m.label == choice]
    has_key = bool(os.getenv("ANTHROPIC_API_KEY"))
    use_llm = st.toggle("Write answers with Claude", value=has_key,
                        help="Off, or with no API key: show the best manual passage instead.")
    if "threshold" not in st.session_state:
        st.session_state.threshold = float(config.GATE_THRESHOLD.get(emb.name, 0.3))
    threshold = st.slider("“I don't know” threshold", 0.0, 1.0, step=0.01, key="threshold",
                          help="If the best match scores below this, the assistant refuses. "
                               "The Evaluate tab recommends a value from the test set.")
    config.GATE_THRESHOLD[emb.name] = threshold
    st.divider()
    st.metric("Manuals indexed", f"{len(indexed)} / {len(catalog)}")
    st.metric("Chunks in ChromaDB", f"{sum(counts.values()):,}")
    st.caption(f"Embedder: `{emb.name}`{f' ({emb.runtime})' if hasattr(emb, 'runtime') else ''} · "
               f"LLM: `{config.CLAUDE_MODEL}`")

tab_lib, tab_inspect, tab_ask, tab_eval = st.tabs(["📚 1. Library", "🔍 2. Inspect chunks", "💬 3. Ask",
                                                   "📊 4. Evaluate"])

# ---------------- 1. library: download + index ----------------
with tab_lib:
    st.subheader("Manual library")
    st.write("Official owner's manual PDFs from each manufacturer's site. Download them, then index them "
             "(parse pages, chunk, embed, store in ChromaDB).")
    rows = []
    for m in catalog:
        mt = m.pdf_path.stat().st_mtime if m.downloaded else 0
        rows.append({"Vehicle": m.label, "Document": m.doc,
                     "Downloaded": "✅" if m.downloaded else "—",
                     "PDF pages": str(page_count(str(m.pdf_path), mt)) if m.downloaded else "—",
                     "Chunks indexed": f"{counts[m.id]:,}" if counts.get(m.id) else "—"})
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    def _download_missing():
        for m in [m for m in catalog if not m.downloaded]:
            bar = st.progress(0.0, text=f"Downloading {m.label}...")
            status = download_manual(m, progress=lambda f, b=bar, l=m.label: b.progress(min(f, 1.0), text=f"Downloading {l}..."))
            bar.progress(1.0, text=f"{m.label}: {status}")

    def _index_new():
        for m in [m for m in catalog if m.downloaded and not counts.get(m.id)]:
            bar = st.progress(0.0, text=f"Indexing {m.label}...")
            s = ingest_manual(m, col, emb, progress=lambda f, b=bar, l=m.label: b.progress(f, text=f"Embedding {l}..."))
            bar.progress(1.0, text=f"{m.label}: {s['pages']} pages → {s['chunks']} chunks in {s['seconds']}s")

    if len(counts) < len(catalog) and st.button("🚀 Set up everything: download missing manuals, then index them",
                                                 type="primary", width="stretch"):
        _download_missing()
        _index_new()
        st.rerun()
    c1, c2, c3 = st.columns(3)
    if c1.button("⬇️ Download missing manuals", width="stretch"):
        _download_missing()
        st.rerun()
    if c2.button("⚙️ Index new manuals", width="stretch"):
        _index_new()
        st.rerun()
    redo = c3.selectbox("Re-index one manual", ["—"] + [m.label for m in catalog if m.downloaded], label_visibility="collapsed")
    if redo != "—" and c3.button(f"Re-index {redo}", width="stretch"):
        m = next(m for m in catalog if m.label == redo)
        with st.spinner(f"Re-indexing {m.label}..."):
            s = ingest_manual(m, col, emb)
        st.success(f"{m.label}: {s['pages']} pages → {s['chunks']} chunks in {s['seconds']}s")
    missing = [m for m in catalog if not m.downloaded]
    if missing:
        with st.expander(f"{len(missing)} manual(s) not downloaded: manual links"):
            for m in missing:
                st.markdown(f"- [{m.label} {m.doc}]({m.url}) → save as `data/manuals/{m.id}.pdf`")
            st.markdown("**On the website**, where you can't save into `data/manuals`, upload the PDF here instead, "
                        "then click **Index new manuals**.")
            target = st.selectbox("Manual to upload", [m.label for m in missing])
            up = st.file_uploader("Owner's manual PDF", type=["pdf"])
            if up is not None and st.button("Save uploaded PDF"):
                data = up.getvalue()
                if not data.startswith(b"%PDF-"):
                    st.error("That file isn't a PDF.")
                else:
                    m = next(m for m in missing if m.label == target)
                    config.MANUALS_DIR.mkdir(parents=True, exist_ok=True)
                    m.pdf_path.write_bytes(data)
                    st.rerun()

# ---------------- 2. inspect: parsing + chunk metadata ----------------
with tab_inspect:
    st.subheader("What the pipeline sees")
    avail = [m for m in catalog if m.downloaded]
    if not avail:
        st.info("Download at least one manual in the Library tab first.")
    else:
        a, b = st.columns([2, 1])
        m = next(x for x in avail if x.label == a.selectbox("Manual", [x.label for x in avail]))
        mt = m.pdf_path.stat().st_mtime
        pages = parsed(str(m.pdf_path), mt)
        pg_nums = [p.page for p in pages]
        n = b.number_input("PDF page", min_value=pg_nums[0], max_value=pg_nums[-1],
                           value=pg_nums[min(len(pg_nums) - 1, 40)], step=1)
        page = next((p for p in pages if p.page == n), None)
        left, right = st.columns([1, 1])
        with left:
            st.image(page_png(str(m.pdf_path), int(n), mt), caption=f"{m.label}, PDF page {n}")
        with right:
            if page is None:
                st.warning("No text on this page (cover or full-page image).")
            else:
                st.markdown(f"**Section (from the PDF bookmarks):** {page.section or '—'}")
                if page.kind != "content":
                    st.info(f"Not indexed: this looks like a {page.kind} page (keywords and page numbers, no answers).")
                st.markdown("**Cleaned text** (running headers, footers and page numbers removed)")
                st.text_area("text", page.text, height=180, label_visibility="collapsed")
                chunks = chunk_pages(m, [page])
                st.markdown(f"**{len(chunks)} chunk(s)** of up to {config.CHUNK_WORDS} words, "
                            f"{config.CHUNK_OVERLAP}-word overlap. Each is stored with this metadata:")
                for c in chunks:
                    with st.expander(c.id):
                        st.json(c.metadata)
                        st.write(c.text)

# ---------------- 3. ask: retrieval, gate, cited answer ----------------
def render_answer(msg):
    out = msg["out"]
    st.markdown(out["text"])
    if out["cited"]:
        st.markdown("  \n".join(f"**[{n}]** {h.citation}" for n, h in out["cited"]))
    searched = (", ".join(manuals[i].label for i in msg["detected"]) + " (detected from question)") if msg["detected"] \
        else (choice if picked_ids else "all manuals")
    st.caption(f"Searched: {searched} · best match {out['gate_score']:.2f} (threshold {msg['threshold']:.2f}) · "
               f"mode: {out['mode']}")
    if out["hits"]:
        with st.expander(f"Sources: top {len(out['hits'])} retrieved chunks"):
            for i, h in enumerate(out["hits"], 1):
                st.markdown(f"**[{i}] {h.citation}** · score {h.score:.2f} · _{h.metadata.get('section') or ''}_")
                st.caption(h.text[:400] + ("..." if len(h.text) > 400 else ""))
            if out["cited"]:
                h = out["cited"][0][1]
                man = manuals[h.metadata["manual_id"]]
                st.image(page_png(str(man.pdf_path), int(h.metadata["page"]), man.pdf_path.stat().st_mtime),
                         caption=f"Cited page: {h.citation}", width=420)


with tab_ask:
    if not counts:
        st.info("No manuals indexed yet. In the Library tab, click **Set up everything** (about 10 to 15 minutes "
                "the first time).")
    if "chat" not in st.session_state:
        st.session_state.chat = []
    if st.session_state.chat and st.button("Clear chat"):
        st.session_state.chat = []
    for msg in st.session_state.chat:
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                render_answer(msg)
            else:
                st.markdown(msg["text"])

    q = st.chat_input("Ask about your car, e.g. “What oil does a 2019 CX-5 take?”")
    if q and counts:
        st.session_state.chat.append({"role": "user", "text": q})
        with st.chat_message("user"):
            st.markdown(q)
        with st.chat_message("assistant"):
            with st.spinner("Searching the manuals..."):
                out = ask(q, col, emb, catalog, vehicle_ids=picked_ids, use_llm=use_llm)
            msg = {"role": "assistant", "out": out, "detected": out["detected"], "threshold": threshold}
            render_answer(msg)
        st.session_state.chat.append(msg)


# ---------------- 4. evaluate: the 50-question test set ----------------
def _pct(v):
    return "n/a" if v is None else f"{v:.0%}"


with tab_eval:
    from rag import evaluate as ev
    st.subheader("Evaluation: 50-question test set")
    testset = ev.load_testset()
    n_ans = sum(q["answerable"] for q in testset)
    n_lab = sum(ev.is_labeled(q) for q in testset if q["answerable"])
    st.write(f"{len(testset)} questions: {n_ans} answerable across the 12 manuals and {len(testset) - n_ans} the "
             f"manuals don't cover (expected reply: “I don't know”). {n_lab} of {n_ans} answerable questions are "
             "labeled with their true page and answer (`python -m rag.cli label`).")
    c1, c2 = st.columns([1, 3])
    eval_llm = c1.toggle("Use Claude (≈50 API calls)", value=False, disabled=not has_key)
    if not counts:
        st.info("Index the manuals in the Library tab first.")
    elif c1.button("▶️ Run evaluation", type="primary", width="stretch"):
        bar = st.progress(0.0, text="Running...")
        done = {"n": 0}

        def _log(line, bar=bar, done=done):
            done["n"] += 1
            bar.progress(done["n"] / len(testset), text=line)
        st.session_state.eval = ev.run(col, emb, catalog, testset=testset, use_llm=eval_llm, log=_log)
        bar.empty()
    if "eval" not in st.session_state and (ev.RESULTS_DIR / "latest.json").exists():
        import json
        st.session_state.eval = json.loads((ev.RESULTS_DIR / "latest.json").read_text(encoding="utf-8"))
    res = st.session_state.get("eval")
    if res:
        s = res["summary"]
        st.caption(f"Run {s['when']} · embedder {s['embedder']} · k={s['k']} · threshold {s['threshold']:.2f} · "
                   f"Claude {'on' if s['llm'] else 'off'} · {s['seconds']}s")
        m = st.columns(3)
        for col_, key, label in zip(m, ["answer_accuracy", "citation_accuracy", "correct_refusals"],
                                    ["Answer accuracy", "Citation accuracy", "Correct refusals"]):
            v, tgt = s[key], s["targets"][key]
            col_.metric(label, _pct(v), None if v is None else f"{v - tgt:+.0%} vs {tgt:.0%} target")
        m2 = st.columns(4)
        m2[0].metric("False refusals", _pct(s["false_refusals"]))
        m2[1].metric("Vehicle routing", _pct(s["vehicle_routing"]))
        m2[2].metric("Retrieval hit@k", _pct(s["retrieval_hit_at_k"]))
        m2[3].metric("Top-1 page", _pct(s["top1_page"]))
        if s["labeled"] < s["answerable"]:
            st.caption("Answer and citation accuracy count labeled questions only. Unlabeled ones are scored "
                       "by topic keyword in the retrieved chunks.")

        st.markdown("**Threshold sweep**: how many questions each threshold gets right")
        sw = pd.DataFrame(res["sweep"]).set_index("threshold")
        st.line_chart(sw[["answerable_ok", "correct_refusals", "total_ok"]])
        rec = s["recommended_threshold"]

        def _apply(v=rec):
            st.session_state.threshold = float(v)
        st.button(f"Use recommended threshold {rec:.2f} ({s['at_recommended']['total_ok']}/{s['questions']} right)",
                  on_click=_apply)

        st.markdown("**Per-question results**")
        df = pd.DataFrame(res["rows"])
        only_miss = st.checkbox("Show misses only", value=True)
        if only_miss:
            df = df[~df["correct"].astype(bool)]
        cols = [c for c in ["id", "question", "category", "correct", "refused", "best_score", "detected",
                            "top_citation", "mode", "answer"] if c in df.columns]
        st.dataframe(df[cols], hide_index=True, width="stretch")
