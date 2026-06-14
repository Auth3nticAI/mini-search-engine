"""Tiny benchmark: build an index over N synthetic docs and time queries.

    python bench.py            # default 20k docs
    python bench.py 50000

Reports index build time, average query latency, and autocomplete latency.
No external deps — uses time.perf_counter and a deterministic word generator.
"""
from __future__ import annotations

import sys
import time

from searchlib import SearchEngine

WORDS = (
    "graph search path tree heap hash index rank query token fuzzy edit distance "
    "dijkstra astar breadth depth merge quick sort binary node edge weight score "
    "prefix trie vector matrix cache bloom filter window stack queue array list map"
).split()


def make_doc(seed: int) -> str:
    # Deterministic pseudo-random doc from the word pool (no Math.random/Date needed).
    out = []
    x = seed * 2654435761 & 0xFFFFFFFF
    for _ in range(12):
        x = (x * 1103515245 + 12345) & 0x7FFFFFFF
        out.append(WORDS[x % len(WORDS)])
    return " ".join(out)


def main() -> None:
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 20_000

    t0 = time.perf_counter()
    engine = SearchEngine()
    engine.add_many({i: make_doc(i) for i in range(n)})
    engine._ensure_vocab()
    build = time.perf_counter() - t0

    queries = ["shortest path graph", "fuzzy edit distance", "heap sort tree", "trie prefix"]
    t0 = time.perf_counter()
    runs = 2000
    for i in range(runs):
        engine.search(queries[i % len(queries)], k=10)
    qlat = (time.perf_counter() - t0) / runs * 1000

    t0 = time.perf_counter()
    for i in range(runs):
        engine.autocomplete("se", k=5)
    alat = (time.perf_counter() - t0) / runs * 1000

    print(f"docs indexed      : {n:,}")
    print(f"vocabulary size   : {len(engine.index.postings):,}")
    print(f"index build time  : {build * 1000:.0f} ms")
    print(f"avg search latency: {qlat:.3f} ms/query")
    print(f"avg autocomplete  : {alat:.3f} ms/query")


if __name__ == "__main__":
    main()
