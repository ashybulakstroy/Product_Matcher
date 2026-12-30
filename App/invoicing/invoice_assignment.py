"""Maximum total documentary relevance under invoice-wide uniqueness."""
from .invoice_identity import product_keys


def maximum_assignment(pools):
    if not any(pools):
        return [None] * len(pools)
    from scipy.optimize import linear_sum_assignment
    import numpy as np

    parent = {}

    def root(key):
        parent.setdefault(key, key)
        while parent[key] != key:
            parent[key] = parent[parent[key]]
            key = parent[key]
        return key

    edges = []
    for i, pool in enumerate(pools):
        for card in pool:
            keys = sorted(product_keys(card))
            if keys:
                for key in keys[1:]:
                    parent[root(key)] = root(keys[0])
                edges.append((i, keys[0], card))
    columns = {}
    best = {}
    for i, key, card in edges:
        j = columns.setdefault(root(key), len(columns))
        weight = float(card.get("allocation_score", card.get("score")) or 0)
        if weight > 0:
            weight += 1e-7 / (1 + i)  # Prefer earlier rows on ties.
        if weight > best.get((i, j), (0,))[0]:
            best[i, j] = weight, card
    weights = np.zeros((len(pools), len(columns) + len(pools)))
    for ij, (weight, _) in best.items():
        weights[ij] = weight
    result = [None] * len(pools)
    for i, j in zip(*linear_sum_assignment(weights, maximize=True)):
        if (i, j) in best:
            result[i] = best[i, j][1]
    return result
