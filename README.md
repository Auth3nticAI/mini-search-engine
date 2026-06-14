# mini-search-engine

![CI](https://github.com/Auth3nticAI/mini-search-engine/actions/workflows/ci.yml/badge.svg)

A small full-text **search engine built from scratch** — no Elasticsearch, no `whoosh`, no
libraries doing the interesting parts. It implements the data structures and algorithms that
real search is made of, wires them into a ranked search API, and backs it all with tests and a
benchmark.

The point of this repo is to show the **algorithmic core**, implemented and tested directly:
an inverted index, BM25 ranking, a trie for autocomplete, and a BK-tree over Levenshtein edit
distance for typo tolerance.

## What it does

```python
from searchlib import SearchEngine

engine = SearchEngine()
engine.add_many({1: "Dijkstra finds the shortest path in a weighted graph",
                 2: "Quicksort partitions around a pivot"})

engine.search("shortes path")     # typo tolerated -> doc 1, BM25-ranked
engine.autocomplete("se")          # ["search", "separate", ...] by frequency
```

- **Ranked search** — BM25 over an inverted index, top-k via a heap.
- **Autocomplete** — prefix trie, completions ordered by corpus frequency.
- **Typo tolerance** — unknown query terms are repaired to the nearest known term using a
  BK-tree (metric tree over edit distance), then searched normally.

## The pieces (and why each data structure)

| Component | File | Data structure / algorithm | Why |
|---|---|---|---|
| Tokenizer | `searchlib/tokenizer.py` | normalize + stopword filter | turn text into comparable terms |
| Inverted index | `searchlib/inverted_index.py` | hash map: term → postings | find matching docs without scanning the corpus |
| Ranking | `searchlib/bm25.py` | BM25 + top-k heap | order by relevance, not just match |
| Autocomplete | `searchlib/trie.py` | prefix tree + heap | fast prefix completion, top-k by weight |
| Edit distance | `searchlib/edit_distance.py` | Levenshtein DP (rolling rows) | measure typo similarity |
| Fuzzy lookup | `searchlib/bk_tree.py` | BK-tree (metric tree) | find near terms without comparing against all of them |
| Orchestration | `searchlib/engine.py` | — | repair → rank → return |

## Complexity

| Operation | Time | Notes |
|---|---|---|
| Index a document of *L* tokens | O(L) | hash-map postings updates |
| Levenshtein(*m*, *n*) | O(m·n) time, O(min(m,n)) space | two rolling rows |
| Trie autocomplete (prefix *p*, *m* completions) | O(p + m + m·log k) | heap for top-k, not a full sort |
| BK-tree fuzzy query | sub-linear in practice | triangle-inequality pruning over the vocabulary |
| BM25 search, query of *q* terms | O(Σ \|postings(t)\|·log k) | only touches docs that contain a query term |

## Benchmark

`python bench.py 20000` on a single core:

```
docs indexed      : 20,000
index build time  : ~120 ms
avg search latency: ~3 ms/query
avg autocomplete  : ~0.002 ms/query
```

(Numbers vary by machine; reproduce with `python bench.py [num_docs]`.)

## Run it

```bash
pip install -r requirements.txt
pytest -q                                  # 22 tests
python bench.py                            # benchmark
uvicorn api.main:app --reload              # API at http://localhost:8000/docs
# or: docker build -t mini-search . && docker run -p 8000:8000 mini-search
```

### API

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/search?q=&k=&fuzzy=` | ranked results (fuzzy on by default) |
| `GET` | `/autocomplete?prefix=&k=` | prefix completions |
| `POST` | `/index` | add `{ "documents": { "1": "text", ... } }` |
| `GET` | `/stats` | doc count, vocab size, avg length |

```bash
curl "http://localhost:8000/search?q=shortes%20path"     # typo still finds Dijkstra's
```

## Tests

`pytest -q` — 22 tests covering each data structure in isolation (known Levenshtein values,
BK-tree pruning correctness, trie ordering, IDF/BM25 ranking) plus end-to-end search, fuzzy
repair, and autocomplete on a sample corpus. Runs in CI on every push.
