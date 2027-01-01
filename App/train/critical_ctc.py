"""Critical symbols in product names, used only during training and validation."""
import re

import torch
from rapidfuzz.distance import Levenshtein
from torch.nn import functional as F

from App.ocr.receipt_lexicon import signature, codes


def article_tokens(text):
    # Keep separators inside hyphenated and slash-separated part numbers.
    tokens = re.findall(r'[^\W_]+(?:[-_/][^\W_]+)*', text)
    return tuple(t for t in tokens if any(c.isdigit() for c in t)
                 and any(c.isalpha() for c in t))


def critical_key(text):
    return signature(text), codes(text), article_tokens(text)


def critical_fields(text):
    """Separate streams so a recovered digit cannot hide a new diameter error."""
    groups, identifiers, articles = critical_key(text)
    return (*groups, identifiers, articles)


def new_critical_errors(truth, before, after):
    """Compare error locations in reference coordinates, including broken lines."""
    regressions = set()
    for i, (label, old, new) in enumerate(zip(truth, before, after, strict=True)):
        if old == new:
            continue
        fields = zip(critical_fields(label), critical_fields(old), critical_fields(new))
        for expected, prior, current in fields:
            if prior == current:
                continue
            ref = '\n'.join(expected)
            def errors(tokens):
                return [(op.tag, op.src_pos) for op in Levenshtein.editops(ref, '\n'.join(tokens))]
            remaining = errors(prior)
            for error in errors(current):
                if error not in remaining:
                    regressions.add(i)
                    break
                remaining.remove(error)
    return regressions


def critical_ctc(scores, sequences, chars):
    """Full CTC plus a second CTC alignment for digits and diameter symbols.

    Non-numeric probabilities are combined with blank for the second alignment.
    A line without numbers still penalizes hallucinated digits. The projection
    is discarded at inference and adds no parameters to the recognizer.
    """
    lengths = [len(seq) for seq in sequences]
    frames = [scores.size(0)] * len(lengths)
    target = scores.new_tensor([i for seq in sequences for i in seq], dtype=torch.long)
    logp = scores.log_softmax(-1)
    base = F.ctc_loss(logp, target, frames, lengths, reduction='none', zero_infinity=True)
    texts = [''.join(chars[i] for i in seq) for seq in sequences]
    weights = scores.new_tensor([1.5 if article_tokens(t) else 1. for t in texts])
    keep = [i for i, c in enumerate(chars) if c.isdigit() or c in ('Ø','ø')]
    other = [i for i in range(len(chars)) if i not in keep]
    indices = {v: i + 1 for i, v in enumerate(keep)}
    reduced = [[indices[v] for v in seq if v in indices] for seq in sequences]
    compact = torch.cat((logp[:, :, other].logsumexp(-1, keepdim=True), logp[:, :, keep]), -1)
    symbols = scores.new_tensor([i for seq in reduced for i in seq], dtype=torch.long)
    extra = F.ctc_loss(compact, symbols, frames, [len(s) for s in reduced],
                       reduction='none', zero_infinity=True)
    diameter = scores.new_tensor([1.5 if 'Ø' in t or 'ø' in t else 1. for t in texts])
    return ((weights * base + .85 * diameter * extra) / scores.new_tensor(lengths).clamp_min(1)).mean()
