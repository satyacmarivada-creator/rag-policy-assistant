"""Hybrid retrieval: keyword search (BM25) and embedding search, merged with reciprocal rank fusion (RRF),
then reranked by a cross-encoder that reads the question and each passage together.

The embedding and reranking models are passed in, so tests use small stand-ins and need no model download.
"""
import re
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from rank_bm25 import BM25Okapi

from .chunking import Chunk

MODES = ["bm25", "dense", "hybrid", "hybrid+rerank"]
RRF_K = 60  # the usual constant: dampens the advantage of the very top ranks

STOPWORDS = set("""a an and are as at be by can do does for from how i if in is it its me my of on or our
should the their there this to was we what when where which who will with you your""".split())


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+(?:[.,][0-9]+)?", text.lower()) if t not in STOPWORDS]


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> np.ndarray: ...


class Reranker(Protocol):
    def score(self, query: str, texts: list[str]) -> list[float]: ...


@dataclass
class Hit:
    chunk: Chunk
    score: float          # the score that ordered this list (BM25, cosine, RRF or reranker score)
    bm25_rank: int | None = None
    dense_rank: int | None = None
    rerank_score: float | None = None


def rrf(rankings: list[list[int]], k: int = RRF_K) -> list[tuple[int, float]]:
    """Reciprocal rank fusion of several rankings of item indices: score = sum of 1 / (k + rank)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: -x[1])


class Retriever:
    def __init__(self, chunks: list[Chunk], embedder: Embedder, reranker: Reranker | None = None,
                 vectors: np.ndarray | None = None):
        self.chunks, self.embedder, self.reranker = chunks, embedder, reranker
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])
        vectors = embedder.embed([c.text for c in chunks]) if vectors is None else vectors
        self.vectors = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

    def bm25_ranking(self, query: str, n: int) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)[:n]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def dense_ranking(self, query: str, n: int) -> list[tuple[int, float]]:
        q = self.embedder.embed([query])[0]
        sims = self.vectors @ (q / np.linalg.norm(q))
        order = np.argsort(-sims)[:n]
        return [(int(i), float(sims[i])) for i in order]

    def search(self, query: str, mode: str = "hybrid+rerank", top_k: int = 4, candidates: int = 20) -> list[Hit]:
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        bm25 = self.bm25_ranking(query, candidates)
        if mode == "bm25":
            return [Hit(self.chunks[i], s, bm25_rank=r) for r, (i, s) in enumerate(bm25[:top_k], 1)]
        dense = self.dense_ranking(query, candidates)
        if mode == "dense":
            return [Hit(self.chunks[i], s, dense_rank=r) for r, (i, s) in enumerate(dense[:top_k], 1)]
        bm25_rank = {i: r for r, (i, _) in enumerate(bm25, 1)}
        dense_rank = {i: r for r, (i, _) in enumerate(dense, 1)}
        fused = rrf([[i for i, _ in bm25], [i for i, _ in dense]])
        hits = [Hit(self.chunks[i], s, bm25_rank.get(i), dense_rank.get(i)) for i, s in fused]
        if mode == "hybrid":
            return hits[:top_k]
        if self.reranker is None:
            raise ValueError("hybrid+rerank needs a reranker")
        pool = hits[:candidates]
        for hit, s in zip(pool, self.reranker.score(query, [h.chunk.text for h in pool])):
            hit.rerank_score = hit.score = float(s)
        return sorted(pool, key=lambda h: -h.score)[:top_k]


class FastEmbedder:
    """Local ONNX embedding model (fastembed). Runs on CPU; no server needed."""

    def __init__(self, model: str):
        from fastembed import TextEmbedding
        self.model = TextEmbedding(model)

    def embed(self, texts: list[str]) -> np.ndarray:
        return np.array(list(self.model.embed(texts)), dtype=np.float32)


class FastReranker:
    """Local ONNX cross-encoder (fastembed). Scores are logits: higher means more relevant."""

    def __init__(self, model: str):
        from fastembed.rerank.cross_encoder import TextCrossEncoder
        self.model = TextCrossEncoder(model)

    def score(self, query: str, texts: list[str]) -> list[float]:
        return list(self.model.rerank(query, texts))
