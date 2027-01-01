import hashlib, json, os
import pytest
from services import rag
from services.chunking import chunk_pages
from services.pdf_processor import extract
from services.vector_store import VectorStore, Embedder

def fake(texts):  # bag-of-words stand-in for the real model
    out = []
    for t in texts:
        v = [0.0] * 384; v[0] = 0.01
        for w in t.lower().split(): v[int(hashlib.md5(w.encode()).hexdigest(), 16) % 384] += 1
        out.append(v)
    return out

@pytest.fixture
def store(): return VectorStore(fake, "t", path=":memory:")

def load():
    data = open("data/sample_paper.pdf", "rb").read()
    doc_id, pages = extract(data, "s.pdf")
    return doc_id, pages, chunk_pages(pages, doc_id, "s.pdf", 200, 40)

def test_extract_and_metadata():
    doc_id, pages, chunks = load()
    assert [p for p, _ in pages] == [1, 2, 3]
    assert all(c["doc_id"] == doc_id and c["doc_name"] == "s.pdf" and len(c["text"]) <= 200 for c in chunks)
    assert any(c["page"] == 3 and "Limitations" in c["section"] for c in chunks)

def test_invalid_pdf():
    with pytest.raises(ValueError): extract(b"hello", "x.pdf")

def test_store_dedupe_and_filter(store):
    doc_id, _, chunks = load()
    assert store.add(chunks) and not store.add(chunks)
    store.add(chunk_pages([(1, "MobileNetV2 other paper")], "b" * 64, "b.pdf"))
    assert {c["doc_id"] for c in store.search("MobileNetV2", [doc_id])} == {doc_id}


def test_local_vector_store_reuses_one_qdrant_client(monkeypatch, tmp_path):
    from services import vector_store

    created = []

    class FakeLocalClient:
        def __init__(self, path):
            created.append(path)

        def close(self):
            pass

        def collection_exists(self, name):
            return True

        def count(self, name, count_filter=None, exact=True):
            return type("Count", (), {"count": 0})()

    monkeypatch.setattr(vector_store, "QdrantClient", FakeLocalClient)
    vector_store._local_clients.clear()

    first = VectorStore(fake, "paperlens", path=str(tmp_path))
    second = VectorStore(fake, "paperlens", path=str(tmp_path))

    assert first.db is second.db
    assert len(created) == 1

def test_citations_and_missing(store):
    assert rag.validate("a [S1, S9]", 2) == ("a [S1]", [1])
    doc_id, _, chunks = load(); store.add(chunks)
    assert rag.answer(store, lambda *a: "Uncited claim", "dataset?", [doc_id])[0] == rag.NOT_FOUND
    text, src = rag.answer(store, lambda *a: "LeafSet [S1]", "dataset?", [doc_id], min_score=0)
    assert text == "LeafSet [S1]" and src[0]["page"] in (1, 2, 3)
    assert rag.answer(store, None, "q", ["none"])[0] == rag.NOT_FOUND
    vals, _ = rag.extract_fields(store, lambda *a: json.dumps({"Dataset": "LeafSet [S1]"}), doc_id, ["Dataset", "Results"])
    assert vals["Results"] == rag.MISSING

@pytest.mark.skipif(not os.getenv("RUN_MODEL_TESTS"), reason="downloads the model")
def test_embedding_dimension():
    assert len(Embedder("sentence-transformers/all-MiniLM-L6-v2")(["x"])[0]) == 384


class MockStore:
    def __init__(self, chunks_by_query=None, default=None):
        self.chunks_by_query = chunks_by_query or {}
        self.default = default or []
        self.calls = []

    def search(self, query, doc_ids, k=5, min_score=0.0):
        self.calls.append((query, doc_ids, k, min_score))
        return self.chunks_by_query.get(query, self.default)[:k]


def chunk(doc_id, doc_name, page, text, score=0.8):
    return {
        "doc_id": doc_id,
        "doc_name": doc_name,
        "page": page,
        "section": "",
        "chunk_id": f"{doc_id[:12]}-1",
        "text": text,
        "score": score,
    }


def test_answer_factual_question_from_retrieved_pdf():
    store = MockStore(default=[chunk("a" * 64, "veritrail.pdf", 2,
                                    "The VeriTrail-RCA pipeline has three stages.")])
    llm = lambda system, user, json_mode=False: "It has three stages: detect, explain, and trace [S1]."
    text, sources = rag.answer(store, llm, "What are the three stages?", ["a" * 64])
    assert "three stages" in text.lower()
    assert sources[0]["doc_name"] == "veritrail.pdf"
    assert sources[0]["page"] == 2


def test_answer_exact_experimental_result():
    store = MockStore(default=[chunk("a" * 64, "veritrail.pdf", 7,
                                    "The contradiction checker achieves 91.4 percent precision and 88.2 percent recall.")])
    llm = lambda system, user, json_mode=False: "It reports 91.4 percent precision and 88.2 percent recall [S1]."
    text, sources = rag.answer(store, llm,
                               "What exact result does the contradiction checker report?", ["a" * 64])
    assert "91.4" in text and "88.2" in text
    assert sources[0]["page"] == 7


def test_answer_accepts_unicode_citation_and_preserves_page():
    store = MockStore(default=[chunk("a" * 64, "veritrail.pdf", 4,
                                    "Top-1 accuracy is 31.5 percent compared with 21.3 percent.")])
    llm = lambda system, user, json_mode=False: (
        "VeriTrail-RCA attains 31.5 percent, versus 21.3 percent 【S1†page4】"
    )
    text, sources = rag.answer(store, llm, "What is the Top-1 accuracy improvement?", ["a" * 64])
    assert "31.5" in text
    assert text.endswith("[S1]")
    assert sources[0]["page"] == 4


def test_answer_specific_paper_with_multiple_papers():
    a = "a" * 64
    b = "b" * 64
    store = MockStore(default=[
        chunk(a, "veritrail.pdf", 4, "VeriTrail contradiction checking result: 91 percent."),
        chunk(b, "other.pdf", 9, "The other paper uses a separate baseline."),
    ])
    llm = lambda system, user, json_mode=False: "VeriTrail reports 91 percent [A-S1]."
    text, sources = rag.answer(store, llm, "What result does VeriTrail report?", [a, b])
    assert "91 percent" in text
    assert sources[0]["label"] == "A-S1"
    assert all(source["doc_name"] in ("veritrail.pdf", "other.pdf") for source in sources)


def test_unavailable_answer_returns_fallback():
    store = MockStore(default=[chunk("a" * 64, "veritrail.pdf", 3,
                                    "The paper discusses root-cause analysis.")])
    llm = lambda system, user, json_mode=False: rag.NOT_FOUND
    text, sources = rag.answer(store, llm, "What is the moon's color in this paper?", ["a" * 64])
    assert text == rag.NOT_FOUND
    assert sources == []


def test_valid_and_invalid_citations():
    chunks = [
        chunk("a" * 64, "a.pdf", 2, "Evidence A"),
        chunk("b" * 64, "b.pdf", 5, "Evidence B"),
    ]
    labels = rag.citation_labels(chunks)
    assert rag.validate("Claim [A-S1]", 2, labels) == ("Claim [A-S1]", [1])
    assert rag.validate("Claim [A-S1] and [Z-S9]", 2, labels) == ("Claim [A-S1] and ", [1])


def test_unicode_citation_normalization():
    assert rag.validate("VeriTrail attains 31.5% 【S2†page4】", 2) == (
        "VeriTrail attains 31.5% [S2]",
        [2],
    )
    assert rag.validate("Evidence 【S2】", 2) == ("Evidence [S2]", [2])


def test_other_paper_citation_is_accepted():
    chunks = [
        chunk("a" * 64, "a.pdf", 2, "Evidence A"),
        chunk("b" * 64, "b.pdf", 5, "Evidence B"),
    ]
    labels = rag.citation_labels(chunks)
    text, used = rag.validate("Other paper evidence 【B-S1†page5】", 2, labels)
    assert text == "Other paper evidence [B-S1]"
    assert used == [2]


def test_nonexistent_and_uncited_answers_are_rejected():
    assert rag.validate("Fabricated [S9]", 2) == ("Fabricated ", [])
    assert rag.validate("No source reference here", 2) == ("No source reference here", [])


def test_fabricated_unicode_page_is_not_trusted():
    chunks = [
        chunk("a" * 64, "a.pdf", 2, "Evidence A"),
        chunk("b" * 64, "b.pdf", 4, "Top-1 is 31.5 percent."),
    ]
    labels = rag.citation_labels(chunks)
    text, used = rag.validate("Result 【B-S1†page999】", 2, labels)
    assert text == "Result [B-S1]"
    assert used == [2]
    sources = rag.cited(chunks, used)
    assert sources[0]["page"] == 4


def test_multiple_citations_are_normalized():
    labels = {1: "S1", 2: "S2"}
    text, used = rag.validate("Compared evidence [S1, S2]", 2, labels)
    assert text == "Compared evidence [S1][S2]"
    assert used == [1, 2]


def test_query_rewriting_preserves_technical_terms():
    def llm(system, user, json_mode=False):
        assert "Preserve every paper name, technical term" in system
        return "VeriTrail contradiction checker ablation 91.4 percent"

    question = "What about the 91.4-percent VeriTrail contradiction checker ablation?"
    rewritten = rag.rewrite(llm, question, ["Earlier unrelated question"])
    assert "VeriTrail" in rewritten
    assert "contradiction checker" in rewritten
    assert "91.4" in rewritten


def test_retrieval_fallback_when_initial_results_are_irrelevant():
    relevant = chunk("a" * 64, "veritrail.pdf", 6,
                     "Ablation removes the contradiction checker and reports the contribution.", 0.72)
    keyword = "ablation contribution contradiction checker"
    store = MockStore(
        chunks_by_query={
            "What does the ablation study report about the contribution of the contradiction checker?":
                [chunk("a" * 64, "veritrail.pdf", 1, "A generic introduction.", 0.20)],
            keyword: [relevant],
        },
        default=[],
    )
    debug = {}
    text, sources = rag.answer(
        store,
        lambda system, user, json_mode=False: "Removing the contradiction checker changes the result [S1].",
        "What does the ablation study report about the contribution of the contradiction checker?",
        ["a" * 64],
        min_score=0.5,
        debug=debug,
    )
    assert text.startswith("Removing")
    assert sources[0]["page"] == 6
    assert debug["fallback_used"] is True
    assert debug["original_question"].startswith("What does")
    assert debug["initial_retrieval"]
    assert debug["fallback_retrieval"]
    assert "Ablation removes" in debug["groq_context"]
    assert debug["raw_llm_response"].startswith("Removing")
    assert debug["citation_validation"]["valid"] is True
