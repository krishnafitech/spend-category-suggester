"""Turn a description into tokens."""
from __future__ import annotations

import re

STOPWORDS = frozenset(
    "a an and are as at be by for from in inc is it ltd llc of on or per the to via with".split()
)


def tokenize(text: str) -> list[str]:
    """Lower case, drop digits and punctuation, split on spaces, drop stopwords and single letters."""
    t = re.sub(r"[0-9]", " ", text.lower())
    t = re.sub(r"[^a-z\s]", " ", t)
    return [w for w in t.split() if len(w) > 1 and w not in STOPWORDS]
