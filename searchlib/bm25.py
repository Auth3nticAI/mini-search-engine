"""Okapi BM25 ranking over an InvertedIndex.

    score(D, Q) = sum_{t in Q} IDF(t) * ( f(t,D) * (k1 + 1) )
                                       / ( f(t,D) + k1 * (1 - b + b * |D|/avgdl) )

    IDF(t) = ln( 1 + (N - df(t) + 0.5) / (df(t) + 0.5) )

k1 controls term-frequency saturation; b controls length normalization.
The +1 inside the IDF log keeps it non-negative (a common, robust variant).
"""
from __future__ import annotations

import heapq
import math

from .inverted_index import InvertedIndex


def idf(index: InvertedIndex, term: str) -> float:
    n = index.num_docs
    df = index.document_frequency(term)
    if df == 0:
        return 0.0
    return math.log(1 + (n - df + 0.5) / (df + 0.5))


def score_query(
    index: InvertedIndex,
    query_terms: list[str],
    *,
    k1: float = 1.5,
    b: float = 0.75,
) -> dict[int, float]:
    """Return {doc_id: score} for every doc matching at least one query term."""
    avgdl = index.avg_doc_length or 1.0
    scores: dict[int, float] = {}
    for term in query_terms:
        postings = index.postings.get(term)
        if not postings:
            continue
        term_idf = idf(index, term)
        for doc_id, tf in postings.items():
            dl = index.doc_length[doc_id]
            denom = tf + k1 * (1 - b + b * dl / avgdl)
            scores[doc_id] = scores.get(doc_id, 0.0) + term_idf * (tf * (k1 + 1)) / denom
    return scores


def top_k(scores: dict[int, float], k: int) -> list[tuple[int, float]]:
    """Top-k (doc_id, score) via a heap — O(n log k), ties broken by doc_id."""
    return heapq.nlargest(k, scores.items(), key=lambda kv: (kv[1], -kv[0]))
