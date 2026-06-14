"""Levenshtein edit distance.

`levenshtein` is the classic O(m*n) time / O(min(m,n)) space dynamic program
(two rolling rows). `bounded_levenshtein` short-circuits once the best possible
distance on a row exceeds `max_distance`, which the BK-tree relies on to stay
cheap for typo-tolerant lookups.
"""
from __future__ import annotations


def levenshtein(a: str, b: str) -> int:
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    # Keep the shorter string as the inner (column) dimension to bound memory.
    if len(a) < len(b):
        a, b = b, a

    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            current.append(min(
                previous[j] + 1,        # deletion
                current[j - 1] + 1,     # insertion
                previous[j - 1] + cost,  # substitution
            ))
        previous = current
    return previous[-1]


def bounded_levenshtein(a: str, b: str, max_distance: int) -> int:
    """Return the edit distance, or `max_distance + 1` if it provably exceeds it."""
    if abs(len(a) - len(b)) > max_distance:
        return max_distance + 1
    if len(a) < len(b):
        a, b = b, a

    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        current = [i]
        row_min = i
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            val = min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + cost)
            current.append(val)
            row_min = min(row_min, val)
        if row_min > max_distance:
            return max_distance + 1
        previous = current
    return previous[-1]
