"""Inverted index: term -> postings list, plus the document statistics BM25
needs (per-document length, average length, document count).
"""
from __future__ import annotations

from collections import defaultdict

from .tokenizer import tokenize


class InvertedIndex:
    def __init__(self) -> None:
        # term -> {doc_id: term_frequency}
        self.postings: dict[str, dict[int, int]] = defaultdict(dict)
        self.doc_length: dict[int, int] = {}
        self.doc_text: dict[int, str] = {}
        self._total_length = 0

    @property
    def num_docs(self) -> int:
        return len(self.doc_length)

    @property
    def avg_doc_length(self) -> float:
        return (self._total_length / self.num_docs) if self.num_docs else 0.0

    def add_document(self, doc_id: int, text: str) -> None:
        if doc_id in self.doc_length:
            raise ValueError(f"doc_id {doc_id} already indexed")
        tokens = tokenize(text)
        self.doc_text[doc_id] = text
        self.doc_length[doc_id] = len(tokens)
        self._total_length += len(tokens)
        counts: dict[str, int] = defaultdict(int)
        for tok in tokens:
            counts[tok] += 1
        for term, tf in counts.items():
            self.postings[term][doc_id] = tf

    def document_frequency(self, term: str) -> int:
        return len(self.postings.get(term, {}))

    def vocabulary(self) -> list[str]:
        return list(self.postings.keys())
