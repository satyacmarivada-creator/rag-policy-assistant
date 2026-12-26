"""Chunking, retrieval, refusal and citation rules, tested with stand-ins for the models (no downloads, no LLM)."""
from pathlib import Path

import numpy as np
import pytest

from rag import config
from rag.answer import NO_ANSWER, NOT_COVERED, Assistant, build_prompt, check_citations
from rag.chunking import FIXED_OVERLAP, FIXED_WORDS, chunk_corpus, chunk_document, parse
from rag.retrieval import Retriever, rrf, tokenize

DOCS = config.DOCS_DIR
LEAVE = DOCS / "leave-policy.md"


class BagOfWordsEmbedder:
    """Stand-in for the embedding model: hashed word counts. Similar wording gives similar vectors."""

    def embed(self, texts):
        out = np.zeros((len(texts), 256), dtype=np.float32)
        for i, t in enumerate(texts):
            for w in tokenize(t):
                out[i, hash(w) % 256] += 1
        return out + 1e-6


class OverlapReranker:
    """Stand-in for the cross-encoder: number of shared words, minus 10 when nothing is shared."""

    def score(self, query, texts):
        q = set(tokenize(query))
        return [len(q & set(tokenize(t))) - (10 if not q & set(tokenize(t)) else 0) for t in texts]


class FakeLLM:
    name = "fake"

    def __init__(self, reply):
        self.reply, self.prompts = reply, []

    def generate(self, system, prompt):
        self.prompts.append(prompt)
        return self.reply


@pytest.fixture(scope="module")
def retriever():
    return Retriever(chunk_corpus(DOCS, "section"), BagOfWordsEmbedder(), OverlapReranker())


# ---------- Chunking ----------

def test_sections_become_chunks_with_a_contextual_header():
    title, sections = parse(LEAVE)
    assert title == "Leave Policy" and [h for h, _ in sections][:3] == ["Overview", "Annual leave", "Sick leave"]
    chunks = chunk_document(LEAVE, "section")
    parental = next(c for c in chunks if c.id == "leave-policy#parental-leave")
    assert parental.text.startswith("Leave Policy > Parental leave\n") and "20 weeks" in parental.text
    assert parental.sections == ["parental-leave"]


def test_plain_sections_have_no_header():
    assert not any(c.text.startswith("Leave Policy >") for c in chunk_document(LEAVE, "section-plain"))


def test_fixed_windows_overlap_and_record_the_sections_they_cover():
    chunks = chunk_document(LEAVE, "fixed")
    first, second = chunks[0].text.split(), chunks[1].text.split()
    assert len(first) == FIXED_WORDS and first[-FIXED_OVERLAP:] == second[:FIXED_OVERLAP]
    assert all(c.sections for c in chunks)
    assert any(len(c.sections) > 1 for c in chunks)  # windows cross section boundaries


def test_every_policy_document_is_chunked():
    docs = {c.doc for c in chunk_corpus(DOCS)}
    assert docs == {p.stem for p in Path(DOCS).glob("*.md")} and len(docs) == 8


def test_unknown_strategy_is_refused():
    with pytest.raises(ValueError):
        chunk_document(LEAVE, "semantic")


# ---------- Retrieval ----------

def test_tokenize_keeps_numbers_and_drops_stopwords():
    assert tokenize("What is the $0.67 per-mile rate?") == ["0.67", "per", "mile", "rate"]


def test_reciprocal_rank_fusion_rewards_items_ranked_well_by_both():
    fused = rrf([[1, 2, 3], [3, 1, 4]])
    assert [i for i, _ in fused][:2] == [1, 3]
    assert fused[0][1] == pytest.approx(1 / 61 + 1 / 62)


@pytest.mark.parametrize("mode", ["bm25", "dense", "hybrid", "hybrid+rerank"])
def test_each_mode_finds_a_direct_question(retriever, mode):
    hits = retriever.search("How many paid sick days per year?", mode, top_k=3)
    assert "leave-policy#sick-leave" in [h.chunk.id for h in hits]


def test_hybrid_hits_carry_both_ranks_and_rerank_scores(retriever):
    top = retriever.search("hotel limit London", "hybrid+rerank", top_k=1)[0]
    assert top.chunk.id == "travel-and-expenses#hotels"
    assert top.bm25_rank and top.dense_rank and top.rerank_score == top.score


def test_unknown_mode_is_refused(retriever):
    with pytest.raises(ValueError):
        retriever.search("x", "magic")


# ---------- Answers: refusal and citations ----------

def test_question_not_covered_is_refused_in_code_without_asking_the_model(retriever):
    llm = FakeLLM("Dogs are welcome [1].")
    result = Assistant(retriever, llm, min_score=-5).answer("zebra xylophone quokka")
    assert result["answer"] == NOT_COVERED and result["covered"] is False and llm.prompts == []
    assert "below -5" in result["reason"]


def test_valid_citations_are_mapped_to_their_passages(retriever):
    result = Assistant(retriever, FakeLLM("Adoptive parents get 12 weeks [1].")).answer(
        "parental leave adoptive parents weeks")
    assert result["covered"] and result["warnings"] == []
    assert result["citations"][0]["id"] == "leave-policy#parental-leave"


def test_citations_to_passages_that_do_not_exist_are_removed_and_flagged(retriever):
    result = Assistant(retriever, FakeLLM("It is 12 weeks [1][7].")).answer("parental leave adoptive weeks")
    assert result["answer"] == "It is 12 weeks [1]."
    assert "do not exist: [7]" in result["warnings"][0]


def test_answers_without_citations_get_a_warning(retriever):
    result = Assistant(retriever, FakeLLM("It is 12 weeks.")).answer("parental leave adoptive weeks")
    assert "no citations" in result["warnings"][0]


def test_the_model_saying_not_covered_is_reported_as_not_covered(retriever):
    result = Assistant(retriever, FakeLLM("The policies I have do not cover that.")).answer("annual leave dogs")
    assert result["covered"] is False and result["warnings"] == []


def test_prompt_numbers_passages_and_names_their_source(retriever):
    hits = retriever.search("hotel limit London", "hybrid+rerank", top_k=2)
    prompt = build_prompt("What is the hotel limit?", hits)
    assert prompt.startswith("Passages:\n\n[1] (Travel and Expenses Policy > Hotels)")
    assert "[2] (" in prompt and prompt.endswith("Question: What is the hotel limit?")


def test_check_citations_orders_and_deduplicates():
    assert check_citations("A [2], B [1], C [2], D [9]", 4) == ([2, 1], [9])


# ---------- Web API ----------

def test_api_answers_and_validates(retriever, monkeypatch):
    from fastapi.testclient import TestClient
    import app as webapp
    monkeypatch.setattr(webapp, "_assistant", Assistant(retriever, FakeLLM("Adoptive parents get 12 weeks [1].")))
    client = TestClient(webapp.app)
    r = client.post("/api/ask", json={"question": "parental leave adoptive weeks"})
    assert r.status_code == 200 and r.json()["citations"][0]["id"] == "leave-policy#parental-leave"
    assert client.post("/api/ask", json={"question": "hi"}).status_code == 422          # too short
    assert client.post("/api/ask", json={"question": "sick days", "mode": "magic"}).status_code == 400
    info = client.get("/api/info").json()
    assert info["model"] == "fake" and "hybrid+rerank" in info["modes"] and len(info["examples"]) == 4
    assert client.get("/").text.startswith("<!DOCTYPE html>")


@pytest.mark.parametrize("reply", ["[1]", "", " [2]. "])
def test_a_reply_with_no_words_is_not_shown_as_an_answer(retriever, reply):
    result = Assistant(retriever, FakeLLM(reply)).answer("parental leave adoptive weeks")
    assert result["answer"] == NO_ANSWER and result["covered"] is False
    assert "no answer text" in result["warnings"][0]
