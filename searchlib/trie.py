"""Prefix trie for autocomplete.

Each inserted term carries a weight (we use corpus frequency). A prefix query
walks to the prefix node, collects every completion in its subtree, and returns
the top-k by weight using a heap — O(p + m + m log k) for prefix length p and m
completions, rather than sorting the whole subtree.
"""
from __future__ import annotations

import heapq
from dataclasses import dataclass, field


@dataclass
class _Node:
    children: dict[str, "_Node"] = field(default_factory=dict)
    weight: int = 0          # >0 marks the end of a stored term
    is_word: bool = False


class Trie:
    def __init__(self) -> None:
        self._root = _Node()
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def insert(self, word: str, weight: int = 1) -> None:
        node = self._root
        for ch in word:
            node = node.children.setdefault(ch, _Node())
        if not node.is_word:
            self._size += 1
        node.is_word = True
        node.weight += weight

    def contains(self, word: str) -> bool:
        node = self._find(word)
        return bool(node and node.is_word)

    def _find(self, prefix: str) -> _Node | None:
        node = self._root
        for ch in prefix:
            nxt = node.children.get(ch)
            if nxt is None:
                return None
            node = nxt
        return node

    def complete(self, prefix: str, k: int = 5) -> list[tuple[str, int]]:
        """Top-k (word, weight) completions of `prefix`, highest weight first."""
        start = self._find(prefix)
        if start is None:
            return []
        results: list[tuple[int, str]] = []  # (weight, word)
        stack = [(prefix, start)]
        while stack:
            word, node = stack.pop()
            if node.is_word:
                results.append((node.weight, word))
            for ch, child in node.children.items():
                stack.append((word + ch, child))
        # Highest weight first; break ties alphabetically for determinism.
        top = heapq.nlargest(k, results, key=lambda wr: (wr[0], _neg_str(wr[1])))
        return [(word, weight) for weight, word in top]


def _neg_str(s: str) -> tuple[int, ...]:
    """Sort key that makes alphabetical order act as the tie-breaker under nlargest."""
    return tuple(-ord(c) for c in s)
