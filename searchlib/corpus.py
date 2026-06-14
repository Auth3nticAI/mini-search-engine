"""A tiny built-in corpus so the API and demo work with zero setup."""
from __future__ import annotations

SAMPLE_DOCS: dict[int, str] = {
    1: "The quick brown fox jumps over the lazy dog near the river bank.",
    2: "Dijkstra's algorithm finds the shortest path in a weighted graph.",
    3: "A* search uses a heuristic to guide shortest-path search efficiently.",
    4: "Breadth-first search explores a graph level by level using a queue.",
    5: "Depth-first search explores as far as possible along each branch first.",
    6: "A trie is a prefix tree that makes autocomplete fast and memory friendly.",
    7: "BM25 is a ranking function that scores documents for a search query.",
    8: "The inverted index maps each term to the documents that contain it.",
    9: "Levenshtein edit distance measures how many edits separate two strings.",
    10: "A BK-tree organizes strings by edit distance for fuzzy typo-tolerant lookup.",
    11: "Hash maps give average constant time lookup using a hash function.",
    12: "A binary heap is a complete tree used to implement a priority queue.",
    13: "Quicksort partitions around a pivot and recurses on the two halves.",
    14: "Merge sort divides the array, sorts halves, and merges them in order.",
    15: "The fox and the dog became unlikely friends by the quiet river.",
}
