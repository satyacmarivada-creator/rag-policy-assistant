"""Evaluate retrieval (no LLM needed) and, with --answers, the full answers from the model.

Retrieval: for every chunking strategy and retrieval mode, hit@1, hit@3, hit@k (k = TOP_K, the passages the model
sees) and MRR, overall and for paraphrased questions. A hit is a passage covering the expected section.
Refusal threshold: the reranker's best score for answerable and unanswerable questions.
Answers (--answers): fact recall, correct citations, and refusals for unanswerable questions.

    python -m eval.run_eval              # retrieval only, ~1 minute
    python -m eval.run_eval --answers    # plus answers from the configured LLM
"""
import argparse
import json
import statistics
import time
from pathlib import Path

import yaml

from rag import config
from rag.answer import Assistant
from rag.chunking import chunk_corpus
from rag.llm import build_llm
from rag.retrieval import MODES, FastEmbedder, FastReranker, Retriever

HERE = Path(__file__).parent
STRATEGIES = ["section", "section-plain", "fixed"]


def load_questions() -> list[dict]:
    return yaml.safe_load((HERE / "questions.yaml").read_text())


def first_hit_rank(hits, q) -> int | None:
    for rank, h in enumerate(hits, 1):
        if h.chunk.doc == q["doc"] and q["section"] in h.chunk.sections:
            return rank
    return None


def retrieval_eval(questions, embedder, reranker, k) -> list[dict]:
    answerable = [q for q in questions if q.get("answerable", True)]
    rows = []
    for strategy in STRATEGIES:
        retriever = Retriever(chunk_corpus(config.DOCS_DIR, strategy), embedder, reranker)
        for mode in MODES:
            ranks, t0 = {}, time.perf_counter()
            for q in answerable:
                ranks[q["id"]] = first_hit_rank(retriever.search(q["question"], mode, top_k=10, candidates=max(config.CANDIDATES, 10)), q)
            seconds = (time.perf_counter() - t0) / len(answerable)

            def metrics(qs):
                rs = [ranks[q["id"]] for q in qs]
                return {f"hit@1": sum(r == 1 for r in rs) / len(rs), "hit@3": sum(r is not None and r <= 3 for r in rs) / len(rs),
                        f"hit@{k}": sum(r is not None and r <= k for r in rs) / len(rs),
                        "mrr": sum(1 / r for r in rs if r) / len(rs)}
            row = {"strategy": strategy, "mode": mode, **metrics(answerable),
                   "paraphrase_hit@1": metrics([q for q in answerable if q["style"] == "paraphrase"])["hit@1"],
                   "ms_per_query": round(seconds * 1000),
                   "misses": [q["id"] for q in answerable if not ranks[q["id"]] or ranks[q["id"]] > k]}
            rows.append(row)
            print(f"{strategy:14} {mode:14} hit@1={row['hit@1']:.2f} hit@{k}={row[f'hit@{k}']:.2f} mrr={row['mrr']:.2f}")
    return rows


def threshold_eval(questions, embedder, reranker) -> dict:
    retriever = Retriever(chunk_corpus(config.DOCS_DIR, config.CHUNKING), embedder, reranker)
    tops = {q["id"]: retriever.search(q["question"], "hybrid+rerank", top_k=1, candidates=config.CANDIDATES)[0].score for q in questions}
    yes = sorted(tops[q["id"]] for q in questions if q.get("answerable", True))
    no = sorted(tops[q["id"]] for q in questions if not q.get("answerable", True))
    return {"answerable_min": round(yes[0], 2), "answerable_median": round(statistics.median(yes), 2),
            "unanswerable_max": round(no[-1], 2), "unanswerable_median": round(statistics.median(no), 2),
            "threshold": config.MIN_RERANK_SCORE,
            "answerable_below_threshold": [q["id"] for q in questions if q.get("answerable", True)
                                           and tops[q["id"]] < config.MIN_RERANK_SCORE],
            "unanswerable_above_threshold": [q["id"] for q in questions if not q.get("answerable", True)
                                             and tops[q["id"]] >= config.MIN_RERANK_SCORE]}


def answer_eval(questions, embedder, reranker) -> dict:
    assistant = Assistant(Retriever(chunk_corpus(config.DOCS_DIR, config.CHUNKING), embedder, reranker), build_llm())
    results = []
    for q in questions:
        r = assistant.answer(q["question"])
        if q.get("answerable", True):
            # each fact may list accepted wordings separated by "|"
            facts_ok = all(any(alt.lower() in r["answer"].lower() for alt in f.split("|")) for f in q["facts"])
            cited_ok = any(c["id"].split("#")[0] == q["doc"] and c["id"].endswith("#" + q["section"])
                           for c in r["citations"]) if config.CHUNKING != "fixed" else bool(r["citations"])
            row = {"id": q["id"], "answerable": True, "facts": facts_ok, "cited_correctly": cited_ok,
                   "refused": not r["covered"]}
        else:
            row = {"id": q["id"], "answerable": False, "refused": not r["covered"]}
        row.update(answer=r["answer"], seconds=r["timings"]["generate_s"], warnings=r["warnings"])
        results.append(row)
        print(row["id"], {k: v for k, v in row.items() if k in ("facts", "cited_correctly", "refused")},
              r["answer"][:100].replace("\n", " "))
    yes = [r for r in results if r["answerable"]]
    no = [r for r in results if not r["answerable"]]
    return {"model": assistant.llm.name, "chunking": config.CHUNKING,
            "fact_recall": sum(r["facts"] for r in yes) / len(yes),
            "cited_correctly": sum(r["cited_correctly"] for r in yes) / len(yes),
            "wrongly_refused": sum(r["refused"] for r in yes) / len(yes),
            "refused_unanswerable": sum(r["refused"] for r in no) / len(no),
            "median_generate_s": statistics.median(r["seconds"] for r in yes),
            "results": results}


def write_report(retrieval, threshold, answers, k):
    lines = ["# Evaluation results", "", f"Questions: `eval/questions.yaml`. k = {k} passages given to the model.", "",
             "## Retrieval", "",
             f"| Chunking | Mode | hit@1 | hit@3 | hit@{k} | MRR | Paraphrased hit@1 | ms/query | Missed (not in top {k}) |",
             "|---|---|---|---|---|---|---|---|---|"]
    for r in retrieval:
        lines.append(f"| {r['strategy']} | {r['mode']} | {r['hit@1']:.2f} | {r['hit@3']:.2f} | {r[f'hit@{k}']:.2f} | "
                     f"{r['mrr']:.2f} | {r['paraphrase_hit@1']:.2f} | {r['ms_per_query']} | {', '.join(r['misses']) or '-'} |")
    lines += ["", "## Refusal threshold (best reranker score, hybrid+rerank)", "",
              "| | min / max | median |", "|---|---|---|",
              f"| Answerable questions | min {threshold['answerable_min']} | {threshold['answerable_median']} |",
              f"| Unanswerable questions | max {threshold['unanswerable_max']} | {threshold['unanswerable_median']} |",
              "", f"Threshold `MIN_RERANK_SCORE` = {threshold['threshold']}. "
              f"Answerable below it: {threshold['answerable_below_threshold'] or 'none'}. "
              f"Unanswerable above it: {threshold['unanswerable_above_threshold'] or 'none'}."]
    if answers:
        lines += ["", f"## Answers ({answers['model']}, chunking {answers['chunking']})", "",
                  "| Fact recall | Cited the right passage | Wrongly refused | Refused unanswerable | Median generation time |",
                  "|---|---|---|---|---|",
                  f"| {answers['fact_recall']:.2f} | {answers['cited_correctly']:.2f} | {answers['wrongly_refused']:.2f} | "
                  f"{answers['refused_unanswerable']:.2f} | {answers['median_generate_s']:.1f} s |", "",
                  "Answers that missed a fact or citation:", ""]
        for r in answers["results"]:
            if r["answerable"] and not (r["facts"] and r["cited_correctly"]) or (not r["answerable"] and not r["refused"]):
                lines.append(f"- {r['id']}: {r['answer'][:220]!r}")
    (HERE / "results.md").write_text("\n".join(lines) + "\n")
    (HERE / "results.json").write_text(json.dumps({"retrieval": retrieval, "threshold": threshold,
                                                   "answers": answers}, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true", help="also evaluate answers from the configured LLM")
    args = parser.parse_args()
    questions, k = load_questions(), config.TOP_K
    embedder, reranker = FastEmbedder(config.EMBED_MODEL), FastReranker(config.RERANK_MODEL)
    retrieval = retrieval_eval(questions, embedder, reranker, k)
    threshold = threshold_eval(questions, embedder, reranker)
    print(threshold)
    answers = answer_eval(questions, embedder, reranker) if args.answers else None
    write_report(retrieval, threshold, answers, k)
    print("wrote eval/results.md")


if __name__ == "__main__":
    main()
