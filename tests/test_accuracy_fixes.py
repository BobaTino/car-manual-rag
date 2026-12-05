"""The four accuracy fixes from the first real run: index/TOC/cover pages skipped, synonyms, re-rank, scope check."""
from rag.catalog import Manual
from rag.chunk import chunk_pages
from rag.parse import Page, page_kind
from rag.pipeline import ask
from rag.retrieve import Hit, out_of_scope, rerank, search_text
from test_pipeline import setup  # noqa: F401  (reuse the two-manual fixture)

TOC = "Storage Compartments . . . . . . . . 89 " * 10
INDEX_ROW = "Engine oil, 6-25 Tire pressure, 8-4 Fuses, 6-50"


def test_index_toc_and_cover_pages_are_classified():
    assert page_kind(TOC, "Storage", 90, 300) == "toc"
    assert page_kind("Smart key" + "." * 40 + "4-7 " + "Horn" + "." * 40 + "4-9 ", "", 10, 300) == "content"
    assert page_kind(("Smart key" + "." * 40 + "4-7 ") * 8, "", 10, 300) == "toc"
    assert page_kind(INDEX_ROW, "Alphabetical Index", 610, 620) == "index"
    assert page_kind("2019 ROGUE OWNER'S MANUAL and MAINTENANCE INFORMATION", "", 1, 560) == "cover"
    assert page_kind("Engine oil. Use 0W-20 oil. " * 10, "Maintenance", 200, 560) == "content"
    assert page_kind("Short page in a tiny test PDF.", "Intro", 1, 3) == "content"  # small PDFs keep page 1


def test_chunking_skips_non_content_pages():
    m = Manual("x", "Make", "Model", 2020, "Owner's Manual", "")
    body = "Use SAE 0W-20 engine oil for best fuel economy and cold starts in winter."
    pages = [Page(1, "", TOC, "toc"), Page(2, "Oil", body, "content"), Page(3, "Index", INDEX_ROW * 5, "index")]
    assert [c.metadata["page"] for c in chunk_pages(m, pages)] == [2]


def test_synonyms_add_the_manuals_wording():
    q = search_text("What does the check engine light mean?")
    assert "malfunction indicator lamp" in q and q.count("MIL") == 1  # longest match only, no repeats
    assert "inflation pressure" in search_text("What's the tire pressure on my Civic?")
    assert search_text("How do I open the sunroof?") == "How do I open the sunroof?"


def test_rerank_prefers_chunks_with_the_question_words():
    vague = Hit("Tires wear over time. Inspect them often.", 0.60, {})
    exact = Hit("Recommended cold tire inflation pressure: 35 psi front and rear.", 0.55, {})
    top = rerank([vague, exact], search_text("What is the tire pressure?"), k=2)
    assert top[0] is exact and top[0].score == 0.55  # order changes, the cosine score (used by the gate) doesn't


def test_scope_check_refuses_questions_no_manual_answers(setup):
    cat, emb, col = setup
    for q in ["What's my 2020 Altima's resale value?", "How much does insurance cost for a 2019 Civic?",
              "Where is the nearest Mazda dealer?", "Is a 2019 Rogue more reliable than a 2019 CR-V?"]:
        assert out_of_scope(q), q
    for q in ["What oil does a 2019 Rogue take?", "How do I reset the oil life monitor?",
              "What is the towing capacity?", "How do I use trailer sway control?"]:
        assert out_of_scope(q) is None, q
    out = ask("Where is the nearest Civic dealer?", col, emb, cat, use_llm=False)
    assert out["mode"] == "refused-out-of-scope" and out["text"].startswith("I don't know")
