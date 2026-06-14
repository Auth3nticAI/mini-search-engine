"""Text -> normalized tokens. Lowercase, split on non-alphanumerics, drop
stopwords and single characters. Deliberately simple and dependency-free so the
behavior is easy to reason about (and test).
"""
from __future__ import annotations

import re

_WORD = re.compile(r"[a-z0-9]+")

# A compact English stopword list — enough to matter for ranking without a dependency.
STOPWORDS: frozenset[str] = frozenset(
    """
    a an and are as at be but by for from has have he in is it its of on or that the
    to was were will with this these those then there their they you your i we our us
    """.split()
)


def tokenize(text: str, *, keep_stopwords: bool = False) -> list[str]:
    tokens = _WORD.findall(text.lower())
    if keep_stopwords:
        return [t for t in tokens if len(t) > 1]
    return [t for t in tokens if len(t) > 1 and t not in STOPWORDS]
