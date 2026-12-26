"""Answer a question from the policies: retrieve, decide whether the documents cover it, ask the model,
and check the citations it gives."""
import re
import time


from . import config
from .chunking import chunk_corpus
from .llm import LLM
from .retrieval import FastEmbedder, FastReranker, Hit, Retriever

NO_ANSWER = "Sorry, I could not write an answer to that. Please try rephrasing the question."
NOT_COVERED = "The policies I have do not cover that. Please ask the People Team or the relevant policy owner."

SYSTEM = """You answer employees' questions about Quillmark Robotics policies.
Use only the numbered passages you are given. Cite every fact with its passage number in square brackets,
for example [2]. If the passages do not answer the question, reply exactly:
"The policies I have do not cover that."
Answer in 1 to 3 short sentences. Quote numbers (days, amounts, limits) exactly as written."""

CITATION = re.compile(r"\[(\d+)\]")


def build_prompt(question: str, hits: list[Hit]) -> str:
    passages = "\n\n".join(f"[{n}] ({h.chunk.title} > {h.chunk.section or 'excerpt'})\n{h.chunk.text}"
                           for n, h in enumerate(hits, 1))
    return f"Passages:\n\n{passages}\n\nQuestion: {question}"


def check_citations(text: str, n_passages: int) -> tuple[list[int], list[int]]:
    """(valid passage numbers cited, invalid numbers cited), each in order of first use."""
    cited = list(dict.fromkeys(int(n) for n in CITATION.findall(text)))
    return [n for n in cited if 1 <= n <= n_passages], [n for n in cited if not 1 <= n <= n_passages]


def hit_json(n: int, h: Hit) -> dict:
    return {"n": n, "id": h.chunk.id, "doc": h.chunk.doc, "title": h.chunk.title, "section": h.chunk.section,
            "text": h.chunk.text, "score": round(h.score, 4), "bm25_rank": h.bm25_rank,
            "dense_rank": h.dense_rank,
            "rerank_score": None if h.rerank_score is None else round(h.rerank_score, 3)}


class Assistant:
    def __init__(self, retriever: Retriever, llm: LLM, min_score: float = config.MIN_RERANK_SCORE):
        self.retriever, self.llm, self.min_score = retriever, llm, min_score

    def answer(self, question: str, mode: str = "hybrid+rerank", top_k: int = config.TOP_K) -> dict:
        t0 = time.perf_counter()
        hits = self.retriever.search(question, mode=mode, top_k=top_k, candidates=config.CANDIDATES)
        t1 = time.perf_counter()
        result = {"question": question, "mode": mode, "model": self.llm.name,
                  "passages": [hit_json(n, h) for n, h in enumerate(hits, 1)]}
        top = hits[0].rerank_score if hits and hits[0].rerank_score is not None else None
        if not hits or (top is not None and top < self.min_score):
            # Decided in code: the documents do not cover the question, so the model is not asked to guess.
            return {**result, "answer": NOT_COVERED, "covered": False, "citations": [], "warnings": [],
                    "reason": f"best passage score {top if top is None else round(top, 2)} is below {self.min_score}",
                    "timings": {"retrieve_s": round(t1 - t0, 2), "generate_s": 0.0}}
        text = self.llm.generate(SYSTEM, build_prompt(question, hits)).strip()
        t2 = time.perf_counter()
        if not CITATION.sub("", text).strip(" .\n"):
            # The small model sometimes replies with only a citation such as "[1]": no answer to show.
            return {**result, "answer": NO_ANSWER, "covered": False, "citations": [],
                    "warnings": [f"The model returned no answer text ({text!r})."],
                    "timings": {"retrieve_s": round(t1 - t0, 2), "generate_s": round(t2 - t1, 2)}}
        valid, invalid = check_citations(text, len(hits))
        covered = "do not cover that" not in text.lower()
        warnings = []
        if invalid:
            warnings.append(f"Cited passages that do not exist: {invalid}")
            text = CITATION.sub(lambda m: m.group(0) if int(m.group(1)) in valid else "", text).strip()
        if covered and not valid:
            warnings.append("The answer has no citations, so it cannot be checked against the policies.")
        return {**result, "answer": text, "covered": covered,
                "citations": [{"n": n, "id": hits[n - 1].chunk.id, "title": hits[n - 1].chunk.title,
                               "section": hits[n - 1].chunk.section} for n in valid],
                "warnings": warnings,
                "timings": {"retrieve_s": round(t1 - t0, 2), "generate_s": round(t2 - t1, 2)}}


def build_assistant(llm: LLM | None = None, strategy: str = config.CHUNKING) -> Assistant:
    from .llm import build_llm
    chunks = chunk_corpus(config.DOCS_DIR, strategy)
    retriever = Retriever(chunks, FastEmbedder(config.EMBED_MODEL), FastReranker(config.RERANK_MODEL))
    return Assistant(retriever, llm or build_llm())



