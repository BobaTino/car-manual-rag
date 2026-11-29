"""End-to-end test on two tiny generated PDFs (no internet, no API key, hashing embedder)."""
import pymupdf as fitz
import pytest

from rag.catalog import Manual
from rag.chunk import chunk_pages
from rag.embed import get_embedder
from rag.parse import parse_pdf
from rag.retrieve import detect_vehicle, passes_gate, retrieve
from rag.answer import answer, IDK
from rag.store import add_chunks, get_collection, indexed_counts

PAGES = {
    "civic": [
        ("Introduction", "Welcome to your new vehicle. Read this manual carefully before driving."),
        ("Maintenance", "Engine oil. Use Honda Genuine Motor Oil or a premium-grade 0W-20 detergent oil with the API "
                        "Certification Seal. The engine oil capacity with filter change is 3.7 US qt."),
        ("Tires", "Tire pressure. Check the cold tire pressure monthly. The recommended pressure for front and "
                  "rear tires is 32 psi as shown on the driver's doorjamb label."),
    ],
    "rogue": [
        ("Introduction", "Thank you for choosing this vehicle. This manual explains the controls and features."),
        ("Maintenance", "Engine oil. Use Genuine NISSAN Motor Oil 0W-20 SN. Engine oil capacity with filter is 5.0 US qt "
                        "for the 2.5 liter engine. Change the oil every 5000 miles."),
        ("Tires", "Tire pressure. The recommended cold tire pressure is 35 psi. See the Tire and Loading Information label."),
    ],
}


def make_pdf(path, pages):
    doc = fitz.open()
    toc = []
    for i, (title, body) in enumerate(pages, 1):
        pg = doc.new_page()
        pg.insert_text((50, 40), "Owner's Manual  Running Header", fontsize=8)
        pg.insert_textbox(fitz.Rect(50, 80, 550, 700), f"{title}\n{body}", fontsize=11)
        pg.insert_text((290, 800), str(i), fontsize=8)
        toc.append([1, title, i])
    doc.set_toc(toc)
    doc.save(path)


@pytest.fixture()
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr("rag.config.MANUALS_DIR", tmp_path)
    cat = [Manual("honda-civic-sedan-2020", "Honda", "Civic Sedan", 2020, "Owner's Manual", "", ["civic"]),
           Manual("nissan-rogue-2019", "Nissan", "Rogue", 2019, "Owner's Manual", "", ["rogue"])]
    emb = get_embedder("hashing")
    col = get_collection(emb, path=tmp_path / "chroma")
    for m, key in zip(cat, ["civic", "rogue"]):
        make_pdf(m.pdf_path, PAGES[key])
        add_chunks(col, emb, chunk_pages(m, parse_pdf(m.pdf_path), size=60, overlap=10))
    return cat, emb, col


def test_parse_keeps_pages_and_sections_and_drops_headers(setup):
    cat, *_ = setup
    pages = parse_pdf(cat[0].pdf_path)
    assert [p.page for p in pages] == [1, 2, 3]
    assert pages[1].section == "Maintenance"
    assert all("Running Header" not in p.text for p in pages)


def test_index_has_both_manuals(setup):
    _, _, col = setup
    assert set(indexed_counts(col)) == {"honda-civic-sedan-2020", "nissan-rogue-2019"}


def test_detect_vehicle(setup):
    cat, *_ = setup
    assert detect_vehicle("What oil does a 2020 Civic take?", cat) == ["honda-civic-sedan-2020"]
    assert detect_vehicle("tire pressure on my Nissan", cat) == ["nissan-rogue-2019"]
    assert detect_vehicle("how do I pair my phone", cat) == []


def test_retrieval_is_filtered_and_cites_the_right_page(setup):
    cat, emb, col = setup
    hits, detected = retrieve("What engine oil does the Civic use?", col, emb, cat)
    assert detected == ["honda-civic-sedan-2020"]
    assert all(h.metadata["manual_id"] == "honda-civic-sedan-2020" for h in hits)
    assert hits[0].metadata["page"] == 2
    out = answer("What engine oil does the Civic use?", hits, emb.name, use_llm=False)
    assert "0W-20" in out["text"] and out["cited"][0][1].metadata["page"] == 2


def test_gate_refuses_off_topic_questions(setup):
    cat, emb, col = setup
    hits, _ = retrieve("What is the resale value of a used sailboat?", col, emb, cat)
    assert not passes_gate(hits, emb.name)
    assert answer("resale value of a sailboat", hits, emb.name, use_llm=False)["text"] == IDK
