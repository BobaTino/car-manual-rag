# Car Manual Q&A Assistant

Ask a question about your car and get an answer from the official owner's manual, with the manual and
page it came from. When the manuals don't cover it, the app says "I don't know" instead of guessing.

Software Architecture course project · Final build (adds the accuracy fixes: correct Camry manual, index pages skipped, synonyms + re-rank, scope check).

## Quick start (about 10 minutes, mostly downloads)

Needs Python 3.10 or newer.

```bash
cd car-manual-rag
python -m venv .venv
# macOS / Linux:
source .venv/bin/activate
# Windows (PowerShell):
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
cp .env.example .env          # optional: paste your Anthropic API key into .env
streamlit run app.py
```

The app opens at http://localhost:8501. Then, in the app:

1. **Library tab:** click **Download missing manuals** (12 PDFs, roughly 300 MB in total), then **Index new manuals**.
   The first index run also downloads the MiniLM embedding model (about 90 MB) and takes a few minutes on a laptop.
2. **Inspect chunks tab:** pick a manual and a page to see the cleaned text, its section and the chunks with their metadata.
3. **Ask tab:** ask questions such as "What oil does a 2019 CX-5 take?"
4. **Evaluate tab:** run the 50-question test set, compare against the targets, and apply the recommended "I don't know" threshold.

You can do the same from the command line:

```bash
python -m rag.cli download
python -m rag.cli ingest
python -m rag.cli stats
python -m rag.cli ask "What is the tire pressure for a 2020 Civic?"
python -m rag.cli ask "What's my Altima's resale value?"      # should answer "I don't know"
python -m rag.cli eval                                       # 50-question test set, free (no Claude calls)
python -m rag.cli eval --llm                                 # same, with Claude writing the answers
python -m rag.cli label                                      # add the true page + answer to each question
python -m pytest -q                                          # 14 tests, no internet or API key needed
```

Optional on a laptop: `pip install sentence-transformers` makes MiniLM run on PyTorch instead of ONNX. Same model,
same index; the web host skips it because PyTorch is too large for the free tier.

### If a download fails

Some manufacturer sites block scripted downloads or change links. The Library tab lists each missing
manual's link. Open it in a browser, save the PDF as `data/manuals/<id>.pdf` (the id is shown there and
in `manuals.json`), then click **Index new manuals**. You can also add your own manual by adding an entry
to `manuals.json`.

### Without an API key

Everything except the final answer-writing step runs locally for free. With no `ANTHROPIC_API_KEY` (or with the
"Write answers with Claude" toggle off) the app shows the best-matching sentences from the top manual passage, with its citation.

## Run it as a website (Streamlit Community Cloud, free)

GitHub Pages only serves static files, so the Python app runs on **Streamlit Community Cloud**, which deploys
straight from this GitHub repo and redeploys on every push. The repo is already set up for it: `requirements.txt`
has no PyTorch (MiniLM runs through ChromaDB's built-in ONNX copy, same model and scores), `pysqlite3-binary`
covers the host's old sqlite, and `.streamlit/config.toml` allows PDF uploads.

1. **Push this folder to a GitHub repo** (public or private). `data/`, `.env` and secrets are git-ignored, so no
   manuals or keys get committed.
2. Go to [share.streamlit.io](https://share.streamlit.io), sign in with GitHub, and click **Create app** →
   **Deploy a public app from GitHub**.
   For a private repo, allow Streamlit to see private repos when GitHub asks. After deploying, click **Share** in
   the app and switch it to public so classmates can open the link without a Streamlit account.
3. Pick the repo and branch, set **Main file path** to `app.py` (or `car-manual-rag/app.py` if the app sits in a
   subfolder), and choose a custom URL such as `car-manual-qa`.
4. Open **Advanced settings**: Python **3.12**, and paste into **Secrets** (see `.streamlit/secrets.toml.example`):
   ```toml
   ANTHROPIC_API_KEY = "sk-ant-..."
   APP_PASSWORD = "pick-something"   # optional, but stops strangers spending your API credits
   ```
5. Click **Deploy**. The first build takes a few minutes.
6. Open the site. The 12 manual PDFs (`data/manuals/`) and the prebuilt search index (`data/chroma/`) are
   committed to the repo, so the library is ready right away, with nothing to download or index.

**Keep the repo private.** The manuals are copyrighted by their manufacturers and are committed only for this
coursework demo. The website itself can still be public.

**Adding or changing a manual:** put the PDF in `data/manuals/<id>.pdf`, run `python -m rag.cli ingest`, and commit
both `data/manuals/` and `data/chroma/`. Build the index with the `chromadb` version pinned in `requirements.txt`, or
the website may not be able to open it. If it can't, the Library tab's **Index new manuals** rebuilds it on the server.

## The data: 12 official owner's manuals

| Vehicle | Source |
| --- | --- |
| 2020 Honda Civic Sedan | techinfo.honda.com |
| Toyota Camry Hybrid (OM06293U, likely 2024) | toyota.ca |
| 2014 Ford F-150 | fordservicecontent.com |
| Tesla Model 3 (2024+, English) | tesla.com |
| 2019 Mazda CX-5 | mazdausa.com |
| 2024 Mazda CX-5 | mazdausa.com |
| 2019 Nissan Rogue | owners.nissanusa.com |
| 2023 Nissan Rogue | nissanusa.com |
| 2020 Nissan Altima | owners.nissanusa.com |
| 2020 Kia Telluride | owners.kia.com |
| 2016 Chevrolet Equinox | contentdelivery.ext.gm.com (GM) |
| 2024 Hyundai Elantra | ownersmanual.hyundai.com |

Exact URLs are in `manuals.json`. The manuals are copyrighted by their manufacturers. They are used here for coursework only and are committed to this private repo so the website starts ready.

## Architecture

```
OFFLINE (Library tab / rag.cli ingest)
  manuals.json ─► download.py ─► parse.py ─────────► chunk.py ─────────► embed.py ─► store.py (ChromaDB)
                  PDFs on disk    pages + page # +    ~180-word chunks     MiniLM      vectors + metadata
                                  TOC section,        tagged make/model/
                                  headers stripped    year/doc/page/section

ONLINE (Ask tab / rag.cli ask)
  question ─► retrieve.py ──────────────────────► gate ─────────────► answer.py ─────────► answer + [n] citations
              detect car + year, filtered top-k    best score ≥ threshold?   Claude, sources only    + cited page image
                                                   no ─► "I don't know"
```

| File | Responsibility |
| --- | --- |
| `rag/config.py` | All settings (chunk size, k, threshold, model), overridable by env vars |
| `rag/catalog.py` | Loads `manuals.json` into `Manual` objects |
| `rag/download.py` | Downloads PDFs, checks they really are PDFs |
| `rag/parse.py` | PyMuPDF page-by-page text, header/footer removal, TOC section per page, marks index/contents/cover pages so they aren't indexed |
| `rag/chunk.py` | Word-window chunks that never cross a page, plus metadata |
| `rag/embed.py` | Embedder interface: MiniLM (PyTorch or ONNX, default) or an offline hashing fallback |
| `rag/store.py` | ChromaDB collection (cosine), add/upsert, counts |
| `rag/ingest.py` | Runs parse, chunk, embed, store for each manual |
| `rag/retrieve.py` | Vehicle detection, car-term synonyms, metadata-filtered search, keyword re-rank, relevance gate, scope check |
| `rag/answer.py` | Claude prompt with numbered sources, citation parsing, extractive fallback |
| `rag/pipeline.py` | `ask()`: unlisted-car check, scope check, retrieve, gate, answer. One path shared by the app, CLI and evaluation |
| `rag/evaluate.py` | Runs the test set, scores answers, citations and refusals, sweeps the threshold |
| `evaluation/testset.json` | 40 answerable questions (all 12 manuals) + 10 the manuals don't cover |
| `app.py` | Streamlit UI: Library, Inspect, Ask, Evaluate |
| `tests/` | End-to-end pipeline tests and evaluation tests on generated PDFs |

## Settings

Put these in `.env` or your environment:

| Variable | Default | Meaning |
| --- | --- | --- |
| `ANTHROPIC_API_KEY` | (none) | Enables Claude-written answers |
| `APP_PASSWORD` | (none) | If set, the app asks for this password first (use it on the public website) |
| `CLAUDE_MODEL` | `claude-opus-5-5` | Model for answers |
| `EMBEDDER` | `minilm` | `hashing` = offline fallback, no model download |
| `GATE_THRESHOLD` | 0.35 (minilm) | Below this best-match score, answer "I don't know". You can also tune it live with the slider in the sidebar. |
| `TOP_K` | 5 | Chunks retrieved per question |
| `RERANK_CANDIDATES` / `RERANK_WEIGHT` | 20 / 0.25 | Candidates fetched before the keyword re-rank, and how much keyword overlap counts |
| `CHUNK_WORDS` / `CHUNK_OVERLAP` | 180 / 40 | Chunk size and overlap, in words (re-index after changing) |

## Evaluation (week 2)

`evaluation/testset.json` holds 50 questions: 40 answerable, spread over all 12 manuals (oil, tires, fuel,
emergencies, features, warning lights, towing), and 10 the manuals don't cover (resale value, insurance,
cars not in the library). Run it from the Evaluate tab or `python -m rag.cli eval`. Results go to
`evaluation/results/latest.json` and `latest.csv`.

| Metric | What counts as correct | Target |
| --- | --- | --- |
| Answer accuracy | answer contains a labeled keyword (e.g. `0W-20`) | ≥ 80% |
| Citation accuracy | first citation is a labeled page in the right manual | ≥ 80% |
| Correct refusals | uncovered question gets "I don't know" | ≥ 90% |
| Vehicle routing | search went to exactly the right manual | diagnostic |
| Retrieval hit@k | the answer's page is in the top k chunks | diagnostic |

**Labels.** The true page and answer keyword for each question come from a person reading the manual, not
from the model. `python -m rag.cli label` shows the top 5 chunks for each question; type the chunk numbers that
answer it and the keyword a correct answer must contain. It saves after every question. Until a question is
labeled, its retrieval is scored by a topic keyword and it's left out of answer and citation accuracy.

**Threshold sweep.** The run stores each question's best-match score, then replays the gate at every
threshold from 0.00 to 1.00 and recommends the one that gets the most questions right. In the app, click
**Use recommended threshold** to apply it to the slider; to keep it, set `GATE_THRESHOLD` in `.env`.

## Accuracy fixes (final week)

The first real run (Nov 29) found four problems. Each fix below was scored on the same 50 questions
(MiniLM, k = 5, threshold 0.35, Claude off, so answers are the extractive fallback):

| Fix | Where | What it does |
| --- | --- | --- |
| Correct Camry manual | `manuals.json`, `data/manuals` | OM06263U was the navigation manual; now the Camry Hybrid owner's manual OM06293U. The 3 Camry questions are labeled. |
| Skip index, contents and cover pages | `rag/parse.py`, `rag/chunk.py` | Pages full of dot leaders, the index, and near-empty covers aren't indexed, so they can't outrank the answer page. |
| Synonyms + re-rank | `rag/retrieve.py` | Car terms get the manual's wording ("check engine light" → "malfunction indicator lamp"); the top 20 by meaning are re-ordered by keyword overlap. |
| Second refusal check | `rag/retrieve.py`, `rag/pipeline.py` | Questions about price, insurance, buying, comparisons with other cars or places nearby are refused before searching. Claude, when on, still refuses when the excerpts don't answer. |

| Metric | Nov 29 | After the fixes | Target |
| --- | --- | --- | --- |
| Answer accuracy | 35% | 57% | ≥ 80% |
| Citation accuracy | 51% | 80% | ≥ 80% |
| Correct refusals | 50% | 100% | ≥ 90% |
| Top-1 page | 50% | 80% | |
| Retrieval hit@5 | 92% | 95% | |
| False refusals | 0% | 0% | |

Caveats: the synonym list and the scope check's word list were written while looking at these 50 questions, so they
fit them better than they would fit new ones. On 10 new off-topic questions the app (Claude off) refused 5; all 10 new
answerable questions were answered. Answer accuracy is scored on the extractive fallback; run `python -m rag.cli eval --llm`
with an API key to score Claude's answers.
