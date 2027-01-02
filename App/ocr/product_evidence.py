"""Independent evidence for uncertain Torgsoft names. No 1C substitutions."""
from collections import defaultdict
import re

from rapidfuzz.distance import Levenshtein

from .receipt_lexicon import codes, shape, signature, unroll


def fragments(text):
    # Keep size expressions intact instead of treating each digit as a vote.
    tokens = re.findall(r'Ø?\w+(?:[./,*-]\w+)*', unroll(text))
    return {shape(t) for t in tokens if len(t) >= 3 or t.isdecimal() and len(t) >= 2}


def build_fragments(names):
    index = defaultdict(list)
    for name in names:
        for part in fragments(name):
            index[part].append(name)
    return index


def fragment_match(raw, lex):
    """Look for independent exact anchors, then verify the entire spelling."""
    words = fragments(raw)
    if len(words) < 3 or not any(any(c.isdigit() for c in w) for w in words):
        return None
    pools = [lex.fragments[w] for w in words if w in lex.fragments]
    if not pools or min(map(len, pools)) > 100:
        return None
    hits = defaultdict(int)
    for pool in pools:
        if len(pool) <= 300:
            for name in pool:
                hits[name] += 1
    if not hits:
        return None
    best = max(hits.values())
    leaders = [n for n,count in hits.items() if count == best]
    if best < 3 or len(leaders) != 1:
        return None
    name = leaders[0]
    identity = signature(raw)
    if identity != signature(name) or codes(raw) != codes(name):
        return None
    # One extra word must not settle a choice between two variants of the same size.
    if any(other != name and count >= best - 1 and signature(other) == identity
           for other, count in hits.items()):
        return None
    common = words & fragments(name)
    if sum(len(w)>=4 and w.isalpha() for w in common) < 2:
        return None
    query = shape(unroll(raw))
    if lex.direct.get(query) or Levenshtein.distance(query,shape(unroll(name))) > min(2,len(query)//12):
        return None
    # Never replace an observed word such as a brand or colour with a known sibling.
    if any(w in lex.words for w in words-common if w.isalpha()):
        return None
    for _,score,other in lex.fast_candidates(raw):
        if other != name and score >= .90:
            return None
    return name
