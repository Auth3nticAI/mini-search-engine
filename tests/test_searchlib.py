"""Unit + integration tests for the search engine. Run: pytest -q"""
import math

import pytest

from searchlib.bk_tree import BKTree
from searchlib.bm25 import idf, score_query, top_k
from searchlib.corpus import SAMPLE_DOCS
from searchlib.edit_distance import bounded_levenshtein, levenshtein
from searchlib.engine import SearchEngine
from searchlib.inverted_index import InvertedIndex
from searchlib.tokenizer import tokenize
from searchlib.trie import Trie


# ------------------------------- tokenizer -------------------------------

def test_tokenizer_lowercases_and_drops_stopwords():
    assert tokenize("The Quick Brown Fox!") == ["quick", "brown", "fox"]


def test_tokenizer_drops_single_chars_and_punct():
    assert tokenize("a b1 c, hello-world") == ["b1", "hello", "world"]


# ----------------------------- edit distance -----------------------------

@pytest.mark.parametrize("a,b,d", [
    ("kitten", "sitting", 3),
    ("flaw", "lawn", 2),
    ("", "abc", 3),
    ("same", "same", 0),
    ("book", "back", 2),
])
def test_levenshtein_known_values(a, b, d):
    assert levenshtein(a, b) == d
    assert levenshtein(b, a) == d  # symmetric


def test_bounded_levenshtein_short_circuits():
    # true distance is 3, so a cap of 1 must report "> cap" (== cap + 1)
    assert bounded_levenshtein("kitten", "sitting", 1) == 2
    assert bounded_levenshtein("kitten", "sitting", 3) == 3


# --------------------------------- trie ----------------------------------

def test_trie_autocomplete_orders_by_weight():
    t = Trie()
    t.insert("car", 1)
    t.insert("cart", 5)
    t.insert("care", 3)
    t.insert("dog", 9)
    completions = t.complete("car", k=10)
    assert [w for w, _ in completions] == ["cart", "care", "car"]
    assert t.contains("cart") and not t.contains("ca")


def test_trie_unknown_prefix_returns_empty():
    t = Trie()
    t.insert("hello")
    assert t.complete("zzz") == []


# -------------------------------- BK-tree --------------------------------

def test_bktree_finds_within_distance():
    tree = BKTree()
    for w in ["book", "books", "back", "boon", "cook", "dijkstra"]:
        tree.add(w)
    hits = dict(tree.query("bok", max_distance=1))
    assert "book" in hits and hits["book"] == 1
    assert "dijkstra" not in hits


def test_bktree_nearest_first():
    tree = BKTree()
    for w in ["search", "serch", "smarch", "research"]:
        tree.add(w)
    results = tree.query("serch", max_distance=2)
    assert results[0] == ("serch", 0)  # exact match ranks first


# ---------------------------- inverted index -----------------------------

def test_inverted_index_term_frequencies_and_stats():
    idx = InvertedIndex()
    idx.add_document(1, "the fox fox runs")   # tokens: fox, fox, runs
    idx.add_document(2, "the dog runs")        # tokens: dog, runs
    assert idx.postings["fox"][1] == 2
    assert idx.document_frequency("runs") == 2
    assert idx.num_docs == 2
    # doc1 -> [fox, fox, runs] (3), doc2 -> [dog, runs] (2); "the" is a stopword
    assert idx.avg_doc_length == pytest.approx((3 + 2) / 2)


def test_inverted_index_rejects_duplicate_id():
    idx = InvertedIndex()
    idx.add_document(1, "hello world")
    with pytest.raises(ValueError):
        idx.add_document(1, "again")


# ---------------------------------- BM25 ---------------------------------

def test_idf_is_higher_for_rarer_terms():
    idx = InvertedIndex()
    idx.add_document(1, "common rare")
    idx.add_document(2, "common term")
    idx.add_document(3, "common word")
    assert idf(idx, "rare") > idf(idx, "common")


def test_bm25_ranks_more_relevant_doc_first():
    idx = InvertedIndex()
    idx.add_document(1, "graph graph graph shortest path")
    idx.add_document(2, "a graph mentioned once here")
    idx.add_document(3, "completely unrelated cooking recipe")
    scores = score_query(idx, ["graph"])
    ranked = top_k(scores, 10)
    assert ranked[0][0] == 1            # doc 1 has the highest term frequency
    assert 3 not in dict(scores)        # no match -> not scored


# --------------------------- engine (integration) ------------------------

@pytest.fixture()
def engine():
    e = SearchEngine()
    e.add_many(SAMPLE_DOCS)
    return e


def test_search_finds_relevant_document(engine):
    results = engine.search("shortest path algorithm", k=3)
    assert results, "expected at least one hit"
    top_texts = " ".join(r.text.lower() for r in results)
    assert "dijkstra" in top_texts or "a*" in top_texts or "path" in top_texts


def test_search_is_ranked_descending(engine):
    results = engine.search("search graph", k=5)
    scores = [r.score for r in results]
    assert scores == sorted(scores, reverse=True)


def test_fuzzy_search_tolerates_a_typo(engine):
    # "dijkstre" -> should be repaired to "dijkstra" and still find doc 2
    typo = engine.search("dijkstre", k=3)
    exact = engine.search("dijkstra", k=3)
    assert typo and exact
    assert typo[0].doc_id == exact[0].doc_id


def test_autocomplete_returns_prefixed_terms(engine):
    completions = engine.autocomplete("se", k=10)
    assert all(c.startswith("se") for c in completions)
    assert "search" in completions


def test_correct_maps_typo_to_vocabulary(engine):
    assert engine.correct("serch") == "search"
    # nothing in the vocabulary is within edit distance 2 of this
    assert engine.correct("zzzzzzzz") is None


def test_stats(engine):
    s = engine.stats()
    assert s["num_docs"] == len(SAMPLE_DOCS)
    assert s["vocab_size"] > 0 and s["avg_doc_length"] > 0
