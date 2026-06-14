"""BK-tree: a metric tree over Levenshtein distance for typo-tolerant lookup.

Children of a node are bucketed by their exact distance to that node. A query
for everything within `max_distance` of `word` only needs to descend into
children whose edge distance d satisfies |d - dist(node, word)| <= max_distance
(the triangle inequality), pruning most of the tree.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from .edit_distance import levenshtein


@dataclass
class _Node:
    word: str
    children: dict[int, "_Node"] = field(default_factory=dict)


class BKTree:
    def __init__(self) -> None:
        self._root: _Node | None = None
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(self, word: str) -> None:
        if self._root is None:
            self._root = _Node(word)
            self._size += 1
            return
        node = self._root
        while True:
            d = levenshtein(word, node.word)
            if d == 0:
                return  # already present
            child = node.children.get(d)
            if child is None:
                node.children[d] = _Node(word)
                self._size += 1
                return
            node = child

    def query(self, word: str, max_distance: int) -> list[tuple[str, int]]:
        """All (candidate, distance) pairs within `max_distance`, nearest first."""
        if self._root is None:
            return []
        matches: list[tuple[str, int]] = []
        stack = [self._root]
        while stack:
            node = stack.pop()
            # The true distance is required here: it's what the children were
            # bucketed by, so the triangle-inequality pruning below depends on it.
            d = levenshtein(word, node.word)
            if d <= max_distance:
                matches.append((node.word, d))
            lo, hi = d - max_distance, d + max_distance
            for edge, child in node.children.items():
                if lo <= edge <= hi:
                    stack.append(child)
        matches.sort(key=lambda wd: (wd[1], wd[0]))
        return matches
