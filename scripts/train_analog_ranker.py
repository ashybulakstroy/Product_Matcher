"""Train the calibrated documentary-analog ranker and report honest CV metrics.

Run from repository root:
    python -m scripts.train_analog_ranker

Labels are the 178 non-empty human grades in
``reports/project19_baseline_20261228/review.json``:
  positive: «Документальный аналог», «Близко»;
  negative: «Слабая связь», «Чужой товар».
Easy synthetic negatives (no shared roots/numbers, no type/graph relation,
WRatio < 52) are added with a small weight to anchor the intercept.  All
reported metrics are human-only 5-fold out-of-fold predictions.
"""
from __future__ import annotations

import argparse
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from App.invoicing import analog_features as af
from App.invoicing import product_knowledge as knowledge

DEFAULT_REVIEW = Path("reports/project19_baseline_20261228/review.json")
DEFAULT_CATALOG = Path("data/reference/1c_ref/catalog_1c_current_buh_kz_01_01e211419c01.json")
DEFAULT_OUT = Path("App/invoicing/analog_ranker.json")
DEFAULT_PRICE_SOURCES = (
    Path("reports/graph/after.json"),
    Path("reports/project19_baseline_20261228/after.json"),
)
DEFAULT_OPERATOR_GLOB = "data/output/*/invoice_state.json"

POSITIVE_GRADES = {"Документальный аналог", "Близко"}
PENALTY_FEATURES = {
    "type_conflict", "measure_conflict", "pack_conflict", "attr_conflict",
    "brand_conflict", "color_conflict", "material_conflict", "unit_conflict",
}
# Receipt price and 1C accounting price are not comparable identity evidence;
# the feature stays in the schema for diagnostics but cannot affect the score.
FIXED_ZERO = {"related_type", "price_closeness"}


def norm_name(value):
    return " ".join(str(value or "").casefold().replace("ё", "е").split())


def load_catalog(path):
    data = json.loads(Path(path).read_text("utf-8-sig"))
    items = data["items"]
    by_name = {norm_name(item["name"]): item for item in items}
    return items, by_name


def load_price_meta(paths, extra_glob=None):
    """Collect receipt price/quantity by source name from replay snapshots."""
    meta = {}

    def collect(row):
        name = row.get("a") if isinstance(row, dict) else None
        if name and name not in meta:
            meta[name] = {"price": row.get("price"), "qty": row.get("q")}

    for path in paths:
        if not Path(path).exists():
            continue
        try:
            rows = json.loads(Path(path).read_text("utf-8-sig"))
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        for item in rows if isinstance(rows, list) else []:
            if not isinstance(item, dict):
                continue
            collect(item)
            for row in item.get("rows") or []:
                collect(row)
    if extra_glob:
        for path in sorted(Path(".").glob(extra_glob)):
            try:
                state = json.loads(path.read_text("utf-8-sig"))
                receipt_path = path.parent / "receipt.json"
                receipt = json.loads(receipt_path.read_text("utf-8-sig")) if receipt_path.exists() else {}
            except (OSError, ValueError, json.JSONDecodeError):
                continue
            rows = receipt.get("rows") or []
            for index, row in enumerate(rows):
                if not isinstance(row, dict) or not row.get("a"):
                    continue
                collect(row)
    return meta


def build_human_pairs(review_path, catalog_by_name, meta, snapshot):
    review = json.loads(Path(review_path).read_text("utf-8-sig"))
    pairs = []
    skipped = []
    for row in review:
        grade = row.get("grade")
        candidate = row.get("b")
        if not candidate or grade == "Пропуск":
            continue
        card = catalog_by_name.get(norm_name(candidate))
        if not card:
            skipped.append({"a": row.get("a"), "b": candidate, "reason": "not in catalog"})
            continue
        info = meta.get(row.get("a"), {})
        values = af.pair_features(
            row["a"], candidate, snapshot,
            receipt_price=info.get("price"), accounting_price=card.get("accounting_price"),
            unit=card.get("unit"))
        pairs.append({
            "query": row["a"], "candidate": row["b"], "grade": grade,
            "label": 1 if grade in POSITIVE_GRADES else 0, "features": values,
        })
    return pairs, skipped


def build_easy_negatives(pairs, catalog, snapshot, *, seed, query_limit=80,
                         sample_size=150, per_query=3, max_wratio=52):
    """Deterministic negatives with zero relevance evidence."""
    rng = random.Random(seed)
    query_pool = sorted({pair["query"] for pair in pairs})
    selected_queries = rng.sample(query_pool, min(query_limit, len(query_pool)))
    negatives = []
    for query in selected_queries:
        query_view = af.product_view(query, snapshot)
        found = 0
        for card in rng.sample(catalog, min(sample_size, len(catalog))):
            if query_view.type_id and card.get("name"):
                target_view = af.product_view(card["name"], snapshot)
                if (query_view.type_id and target_view.type_id
                        and af._type_relation(query_view, target_view, snapshot)[0] > 0):
                    continue
            else:
                target_view = af.product_view(card.get("name") or "", snapshot)
            if query_view.roots & target_view.roots or query_view.numbers & target_view.numbers:
                continue
            if af._graph_pair(query_view.norm, query_view.raw, target_view.norm, snapshot)[0]:
                continue
            if af.fuzz.WRatio(query_view.norm, target_view.norm) >= max_wratio:
                continue
            values = af.pair_features(
                query, card["name"], snapshot,
                accounting_price=card.get("accounting_price"), unit=card.get("unit"),
                query_view=query_view, target_view=target_view)
            negatives.append({
                "query": query, "candidate": card["name"], "grade": "easy_negative",
                "label": 0, "features": values,
            })
            found += 1
            if found >= per_query:
                break
    return negatives


def bounds_for_features():
    bounds = []
    for feature in af.FEATURES:
        if feature in FIXED_ZERO:
            bounds.append((0.0, 0.0))
        elif feature in PENALTY_FEATURES:
            bounds.append((-20.0, 0.0))
        else:
            bounds.append((0.0, 20.0))
    return bounds


def fit_constrained_logistic(X, y, weights, lam, *, standardize=True):
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    weights = np.asarray(weights, dtype=float)
    if standardize:
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std < 1e-8] = 1.0
        Z = (X - mean) / std
    else:
        mean = np.zeros(X.shape[1])
        std = np.ones(X.shape[1])
        Z = X
    n, d = Z.shape
    bounds = [(None, None)] + bounds_for_features()

    def objective(beta):
        eta = np.clip(beta[0] + Z @ beta[1:], -40.0, 40.0)
        probability = 1.0 / (1.0 + np.exp(-eta))
        nll = (-np.sum(weights * (y * np.log(probability + 1e-12)
                                  + (1.0 - y) * np.log(1.0 - probability + 1e-12)))
               + 0.5 * lam * np.sum(beta[1:] ** 2))
        gradient = np.r_[np.sum(weights * (probability - y)),
                         Z.T @ (weights * (probability - y)) + lam * beta[1:]]
        return nll, gradient

    result = minimize(
        objective, np.zeros(d + 1), jac=True, method="L-BFGS-B", bounds=bounds,
        options={"maxiter": 500, "ftol": 1e-12, "gtol": 1e-8})
    beta = result.x
    raw_weights = beta[1:] / std
    raw_intercept = float(beta[0] - np.sum(beta[1:] * mean / std))
    return raw_intercept, raw_weights, {
        "success": bool(result.success), "message": str(result.message),
        "iterations": int(result.nit), "objective": float(result.fun),
    }


def sigmoid_values(intercept, weights, X):
    logits = intercept + np.asarray(X, dtype=float) @ np.asarray(weights, dtype=float)
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))


def compute_metrics(y, p, threshold=0.5):
    y = np.asarray(y, dtype=float)
    p = np.asarray(p, dtype=float)
    positive = y == 1
    n_positive = int(positive.sum())
    n_negative = int((~positive).sum())
    if n_positive and n_negative:
        order = np.argsort(p, kind="mergesort")
        ranks = np.empty(len(p), dtype=float)
        ranks[order] = np.arange(1, len(p) + 1)
        auc = float((ranks[positive].sum() - n_positive * (n_positive + 1) / 2)
                    / (n_positive * n_negative))
    else:
        auc = float("nan")
    clipped = np.clip(p, 1e-9, 1.0 - 1e-9)
    logloss = float(-np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped)))
    brier = float(np.mean((p - y) ** 2))
    ece = 0.0
    bins = np.linspace(0.0, 1.0, 11)
    for low, high in zip(bins[:-1], bins[1:]):
        mask = (p >= low) & (p < high if high < 1.0 else p <= high)
        count = int(mask.sum())
        if count:
            ece += count / len(p) * abs(float(p[mask].mean() - y[mask].mean()))
    predicted = p >= threshold
    tp = int((predicted & (y == 1)).sum())
    fp = int((predicted & (y == 0)).sum())
    fn = int((~predicted & (y == 1)).sum())
    tn = int((~predicted & (y == 0)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "threshold": round(float(threshold), 4),
        "auc": round(auc, 4),
        "logloss": round(logloss, 4),
        "brier": round(brier, 4),
        "ece": round(float(ece), 4),
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "n": int(len(y)), "positive": n_positive, "negative": n_negative,
    }


def stratified_folds(y, folds, seed):
    rng = np.random.default_rng(seed)
    positive = np.where(y == 1)[0]
    negative = np.where(y == 0)[0]
    rng.shuffle(positive)
    rng.shuffle(negative)
    assignment = np.empty(len(y), dtype=int)
    for group in (positive, negative):
        for index, row in enumerate(group):
            assignment[row] = index % folds
    return assignment


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--review", type=Path, default=DEFAULT_REVIEW)
    parser.add_argument("--catalog", type=Path, default=DEFAULT_CATALOG)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--lam", type=float, default=1.0)
    parser.add_argument("--easy-weight", type=float, default=0.25)
    parser.add_argument("--threshold", type=float, default=0.30)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--cv-seed", type=int, default=42)
    parser.add_argument("--operator-glob", default=DEFAULT_OPERATOR_GLOB)
    parser.add_argument("--no-easy", action="store_true")
    args = parser.parse_args()

    catalog, catalog_by_name = load_catalog(args.catalog)
    meta = load_price_meta(DEFAULT_PRICE_SOURCES, args.operator_glob)
    snapshot = knowledge.version()

    human, skipped = build_human_pairs(args.review, catalog_by_name, meta, snapshot)
    easy = [] if args.no_easy else build_easy_negatives(
        human, catalog, snapshot, seed=args.seed)
    X_human = np.array([pair["features"] for pair in human], dtype=float)
    y_human = np.array([pair["label"] for pair in human], dtype=float)
    X_easy = np.array([pair["features"] for pair in easy], dtype=float) if easy else np.empty((0, len(af.FEATURES)))
    y_easy = np.zeros(len(easy), dtype=float)

    folds = stratified_folds(y_human, args.folds, args.cv_seed)
    oof = np.zeros(len(y_human), dtype=float)
    easy_oof = []
    for fold in range(args.folds):
        train_mask = folds != fold
        test_mask = folds == fold
        X_train = np.vstack([X_human[train_mask], X_easy]) if easy else X_human[train_mask]
        y_train = np.concatenate([y_human[train_mask], y_easy]) if easy else y_human[train_mask]
        w_train = (np.concatenate([np.ones(int(train_mask.sum())),
                                   np.full(len(easy), args.easy_weight)])
                   if easy else None)
        intercept, weights, _ = fit_constrained_logistic(
            X_train, y_train, w_train, args.lam)
        oof[test_mask] = sigmoid_values(intercept, weights, X_human[test_mask])
        if easy:
            easy_oof.append(sigmoid_values(intercept, weights, X_easy))

    ranker_cv = compute_metrics(y_human, oof, args.threshold)
    heuristic_index = af.FEATURES.index("heuristic_score")
    heuristic_cv = compute_metrics(
        y_human, X_human[:, heuristic_index], 0.5)
    threshold_curve = {
        f"{thr:.2f}": {key: value for key, value in compute_metrics(y_human, oof, thr).items()
                       if key in {"threshold", "precision", "recall", "f1", "tp", "fp", "fn", "tn"}}
        for thr in (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6, 0.65, 0.7)
    }

    X_all = np.vstack([X_human, X_easy]) if easy else X_human
    y_all = np.concatenate([y_human, y_easy]) if easy else y_human
    w_all = (np.concatenate([np.ones(len(y_human)),
                             np.full(len(easy), args.easy_weight)])
             if easy else None)
    intercept, weights, solver = fit_constrained_logistic(
        X_all, y_all, w_all, args.lam)
    train_probability = sigmoid_values(intercept, weights, X_human)
    easy_probability = sigmoid_values(intercept, weights, X_easy) if easy else np.array([])
    train_metrics = compute_metrics(y_human, train_probability, args.threshold)

    # Enforce hard monotonic signs before export (solver already bounds them).
    for index, feature in enumerate(af.FEATURES):
        if feature in FIXED_ZERO:
            weights[index] = 0.0
        elif feature in PENALTY_FEATURES:
            weights[index] = min(0.0, weights[index])
        else:
            weights[index] = max(0.0, weights[index])

    model = {
        "version": 1,
        "name": "analog_logreg_v1",
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "features": list(af.FEATURES),
        "feature_labels": {name: af.FEATURE_LABELS.get(name, name) for name in af.FEATURES},
        "weights": {name: round(float(value), 6) for name, value in zip(af.FEATURES, weights)},
        "intercept": round(float(intercept), 6),
        "threshold": args.threshold,
        "auto_threshold": args.threshold,
        "training": {
            "human_pairs": len(human),
            "human_positive": int(y_human.sum()),
            "human_negative": int((1 - y_human).sum()),
            "easy_negatives": len(easy),
            "easy_weight": args.easy_weight,
            "l2": args.lam,
            "standardized_features": True,
            "bounded_signs": {
                "zero": sorted(FIXED_ZERO),
                "non_positive": sorted(PENALTY_FEATURES),
                "non_negative": sorted(set(af.FEATURES) - PENALTY_FEATURES - FIXED_ZERO),
            },
            "folds": args.folds,
            "seed": args.seed,
            "cv_seed": args.cv_seed,
            "skipped_review_rows": skipped,
            "metadata_sources": [str(path) for path in DEFAULT_PRICE_SOURCES],
            "operator_glob": args.operator_glob,
            "review_file": str(args.review),
            "catalog_file": str(args.catalog),
        },
        "metrics": {
            "evaluation": "out-of-fold human-only predictions",
            "ranker_cv": ranker_cv,
            "heuristic_baseline_cv": heuristic_cv,
            "threshold_curve_cv": threshold_curve,
            "full_fit_on_human": train_metrics,
            "easy_negatives_full_fit": {
                "count": len(easy),
                "mean_probability": round(float(easy_probability.mean()), 4) if len(easy) else 0.0,
                "pass_threshold": int((easy_probability >= args.threshold).sum()),
                "max_probability": round(float(easy_probability.max()), 4) if len(easy) else 0.0,
            },
            "easy_negative_oof_pass_threshold": (
                int(sum((probs >= args.threshold).sum() for probs in easy_oof))
                if easy_oof else 0),
        },
        "caveats": [
            "Weak supervision: 178 human-graded pairs come from a single-candidate review sample (146 positive, 32 negative).",
            "STOCK AND SERVICE ARE HARD FILTERS: availability is checked before scoring and is not an identity feature.",
            "Documentary analogs always require operator review; the model never confirms a match automatically.",
            "Training currently covers a local 1C catalog snapshot; rerun the trainer after catalog or label changes.",
        ],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(model, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"Saved {args.out} with {len(af.FEATURES)} features")
    print(f"Human pairs: {len(human)} (positive {int(y_human.sum())}, negative {int((1 - y_human).sum())})")
    print(f"Easy negatives: {len(easy)}")
    print("Ranker CV:", json.dumps(ranker_cv, ensure_ascii=False))
    print("Heuristic baseline CV:", json.dumps(heuristic_cv, ensure_ascii=False))
    print("Threshold curve (human CV):", json.dumps(threshold_curve, ensure_ascii=False))
    print("Easy negatives full fit:", json.dumps(model["metrics"]["easy_negatives_full_fit"], ensure_ascii=False))
    print("Solver:", json.dumps(solver, ensure_ascii=False))
    nonzero = [(name, round(float(value), 4)) for name, value in
               sorted(zip(af.FEATURES, weights), key=lambda item: -abs(item[1])) if abs(value) > 1e-4]
    print("Weights:", json.dumps(dict(nonzero), ensure_ascii=False))
    if skipped:
        print(f"Skipped review rows: {len(skipped)}")


if __name__ == "__main__":
    main()
