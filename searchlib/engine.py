"""SearchEngine ties the pieces together:

  - InvertedIndex + BM25  -> ranked full-text search
  - Trie                  -> prefix autocomplete (weighted by corpus frequency)
  - BK-tree + Levenshtein -> typo tolerance: unknown query terms are repaired to
                             the nearest known vocabulary term before scoring
"""
from __future__ import annotations

from dataclasses import dataclass

from .bk_tree import BKTree
from .bm25 import score_query, top_k
from .inverted_index import InvertedIndex
from .tokenizer import tokenize
from .trie import Trie


@dataclass
class SearchResult:
    doc_id: int
    score: float
    text: str


class SearchEngine:
    def __init__(self, *, fuzzy_max_distance: int = 2) -> None:
        self.index = InvertedIndex()
        self.trie = Trie()
        self.bk_tree = BKTree()
        self.fuzzy_max_distance = fuzzy_max_distance
        self._vocab_built = False

    # ---------------------------------------------------------------- indexing
    def add(self, doc_id: int, text: str) -> None:
        self.index.add_document(doc_id, text)
        self._vocab_built = False

    def add_many(self, docs: dict[int, str] | list[tuple[int, str]]) -> None:
        items = docs.items() if isinstance(docs, dict) else docs
        for doc_id, text in items:
            self.add(doc_id, text)

    def _build_vocab(self) -> None:
        """(Re)build the trie + BK-tree from index term frequencies. Lazy: only
        runs when the vocabulary changed since the last query."""
        self.trie = Trie()
        self.bk_tree = BKTree()
        for term, postings in self.index.postings.items():
            self.trie.insert(term, weight=sum(postings.values()))
            self.bk_tree.add(term)
        self._vocab_built = True

    def _ensure_vocab(self) -> None:
        if not self._vocab_built:
            self._build_vocab()

    # --------------------------------------------------------------- querying
    def autocomplete(self, prefix: str, k: int = 5) -> list[str]:
        self._ensure_vocab()
        prefix = prefix.lower().strip()
        if not prefix:
            return []
        return [word for word, _weight in self.trie.complete(prefix, k)]

    def correct(self, term: str) -> str | None:
        """Nearest known vocabulary term within the fuzzy radius, or None."""
        self._ensure_vocab()
        if self.trie.contains(term):
            return term
        candidates = self.bk_tree.query(term, self.fuzzy_max_distance)
        return candidates[0][0] if candidates else None

    def search(self, query: str, k: int = 10, *, fuzzy: bool = True) -> list[SearchResult]:
        self._ensure_vocab()
        terms = tokenize(query)
        if fuzzy:
            repaired: list[str] = []
            for t in terms:
                fixed = self.correct(t)
                repaired.append(fixed if fixed is not None else t)
            terms = repaired

        scores = score_query(self.index, terms)
        ranked = top_k(scores, k)
        return [
            SearchResult(doc_id=doc_id, score=score, text=self.index.doc_text[doc_id])
            for doc_id, score in ranked
        ]

    # ------------------------------------------------------------------- stats
    def stats(self) -> dict:
        return {
            "num_docs": self.index.num_docs,
            "vocab_size": len(self.index.postings),
            "avg_doc_length": round(self.index.avg_doc_length, 2),
        }
