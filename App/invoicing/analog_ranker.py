"""Calibrated learned ranker for documentary analogs with explainable contributions."""
from __future__ import annotations

import json
import logging
import math
import os
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from . import analog_features as af
from . import product_knowledge as knowledge
from .automatic_identity import conflicting_use
from .name_fallback import normalize
from .product_terms import is_service_name, lookup_name

MODEL_FILE = Path(__file__).with_name("analog_ranker.json")
MODEL_VERSION = 1
MAX_POOL_CANDIDATES = 140
MAX_RESULTS = 10
MIN_CLOSE_OPTIONS = 5
# Retrieved extras are optional additions to the old rule/graph union, so
# precision matters more than recall for them.
EXTRA_MIN_PROBABILITY = 0.80


def enabled():
    return os.getenv("INVOICE_ANALOG_RANKER", "1").lower() not in {"0", "false", "off"}


@lru_cache(maxsize=2)
def _load_model(path, modified, size):
    data = json.loads(Path(path).read_text("utf-8-sig"))
    if data.get("version") != MODEL_VERSION:
        raise ValueError("Unsupported analog ranker model")
    features = tuple(data["features"])
    if features != af.FEATURES:
        raise ValueError("Feature schema mismatch in analog ranker model")
    weights = tuple(float(data["weights"][name]) for name in features)
    return {
        "features": features,
        "weights": weights,
        "intercept": float(data["intercept"]),
        "threshold": float(data.get("threshold", 0.5)),
        "auto_threshold": float(data.get("auto_threshold", data.get("threshold", 0.5))),
        "name": data.get("name", "analog_logreg_v1"),
        "metrics": data.get("metrics", {}),
        "trained_at": data.get("trained_at", ""),
    }


def model():
    try:
        stat = MODEL_FILE.stat()
        return _load_model(str(MODEL_FILE), stat.st_mtime_ns, stat.st_size)
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError):
        logging.exception("Analog ranker model unavailable")
        return None


def _sigmoid(value):
    if value >= 0:
        z = math.exp(-min(value, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(value, -60.0))
    return z / (1.0 + z)


def contributions(values, weights):
    return [weight * value for weight, value in zip(weights, values, strict=True)]


def raw_logit(values, trained):
    if not trained:
        return None
    return trained["intercept"] + sum(
        weight * value for weight, value in zip(trained["weights"], values, strict=True))


def predict(values, trained=None):
    trained = trained or model()
    if not trained:
        return None, None
    logit = trained["intercept"] + sum(
        weight * value for weight, value in zip(trained["weights"], values, strict=True))
    parts = contributions(values, trained["weights"])
    return _sigmoid(logit), parts


def contribution_items(values, parts, trained=None):
    trained = trained or model()
    features = trained["features"] if trained else af.FEATURES
    result = []
    for index, feature in enumerate(features):
        value = values[index]
        part = parts[index]
        if abs(part) < 0.005:
            continue
        result.append({
            "feature": feature,
            "label": af.FEATURE_LABELS.get(feature, feature),
            "value": round(float(value), 4),
            "value_text": af.feature_value_text(feature, value),
            "contribution": round(float(part), 4),
        })
    return result


def _reason_lines(items, probability):
    positives = sorted((item for item in items if item["contribution"] > 0.05),
                       key=lambda item: -item["contribution"])[:4]
    negatives = sorted((item for item in items if item["contribution"] < -0.05),
                       key=lambda item: item["contribution"])[:3]
    lines = []
    for item in positives:
        lines.append(f"За: {item['label']} ({item['value_text']})")
    for item in negatives:
        lines.append(f"Против: {item['label']} ({item['value_text']})")
    return lines


def predict_pair(query, candidate, snapshot, *, receipt_price=None, accounting_price=None,
                 unit=None, query_view=None, target_view=None, trained=None):
    values = af.pair_features(
        query, candidate, snapshot, receipt_price=receipt_price,
        accounting_price=accounting_price, unit=unit,
        query_view=query_view, target_view=target_view)
    trained = trained or model()
    probability, parts = predict(values, trained)
    items = contribution_items(values, parts or [], trained) if probability is not None else []
    return probability, items, af.feature_dict(values)


def _index_signature(index, snapshot):
    signature = index.get("signature")
    if signature:
        return (signature, snapshot)
    items = index.get("items") or []
    return (snapshot, id(items), len(items),
            tuple(str(card.get("id") or card.get("name")) for card in items[:3]))


@lru_cache(maxsize=4)
def _build_catalog_pool(names, snapshot):
    """Build a lightweight retrieval pool once per catalog snapshot.

    Full ``ProductView`` extraction is deferred to the few candidates that
    pass retrieval gates.  Type ids come from the shared knowledge index so
    the first ranker call reuses work already done by the old analog engine.
    """
    groups = knowledge._index(names, snapshot)
    types = [""] * len(names)
    for tid, entries in groups.items():
        for pos, _label, _fields in entries:
            types[pos] = tid
    norms = []
    roots = []
    by_type = defaultdict(list)
    by_root = defaultdict(list)
    for pos, name in enumerate(names):
        canonical = lookup_name(name)
        norm = normalize(canonical)
        norms.append(norm)
        words = tuple(word for word in norm.split()
                      if word not in af._STOPWORDS and len(word) >= 2
                      and not word.replace(".", "", 1).replace(",", "", 1).isdigit())
        root_set = frozenset(af._root(word) for word in words)
        roots.append(root_set)
        for root in root_set:
            by_root[root].append(pos)
        if types[pos]:
            by_type[types[pos]].append(pos)
    return {
        "types": tuple(types),
        "norms": tuple(norms),
        "roots": tuple(roots),
        "by_type": dict(by_type),
        "by_root": dict(by_root),
    }


def _include_related_types(view, snapshot):
    result = set()
    if not view.type_id:
        return result
    paths, relatives, _ = knowledge._relations(snapshot)
    data = knowledge.load(snapshot)
    result.add(view.type_id)
    result.update(relatives.get(view.type_id, ()))
    purposes = data.get("document_matching", {}).get("type_purposes", {})
    broad = view.purpose_group or purposes.get(view.type_id)
    if broad:
        result.update(key for key, value in purposes.items() if value == broad)
    card = knowledge.source_card(view.canonical, snapshot) or knowledge.source_card(view.raw, snapshot) or {}
    search = card.get("search_profile") or {}
    result.update(search.get("related_type_ids", ()))
    hint = (search.get("category_hint") or {}).get("type_id")
    if hint:
        result.add(hint)
    result.update(search.get("category_peers", ()))
    path = paths.get(view.type_id)
    if path:
        for tid, other in paths.items():
            if other and other[:2] == path[:2]:
                result.add(tid)
    return result


def _quick_lexical(view, other_roots):
    if not view.roots or not other_roots:
        return 0.0
    common = sum(1 for root in view.roots if any(af._token_matches(root, x) for x in other_roots))
    return common / max(1, len(view.roots))


def _wide_positions(query_view, snapshot, pool):
    norms = pool["norms"]
    positions = {}
    relevant_types = _include_related_types(query_view, snapshot)
    for tid in relevant_types:
        for pos in pool["by_type"].get(tid, ()):
            positions[pos] = "type"
    # Lexical retrieval over the entire catalog catches OCR-noisy names and
    # product words the type parser did not recognize.
    if query_view.norm:
        from rapidfuzz import fuzz, process
        for _choice, _score, pos in process.extract(
                query_view.norm, norms, scorer=fuzz.WRatio, limit=70, score_cutoff=44):
            positions.setdefault(pos, "lexical")
    # Word-stem posting lists catch exact product phrases whose type parser
    # picked a different (often broader tool) type, e.g. "полотна для
    # электролобзика" -> "Электролобзики" instead of blade type T0141.
    if query_view.roots:
        counts = defaultdict(int)
        for root in query_view.roots:
            for pos in pool["by_root"].get(root, ()):
                counts[pos] += 1
        minimum = 1 if len(query_view.roots) == 1 else max(2, (len(query_view.roots) + 1) // 2)
        ranked_roots = sorted(
            ((count, pos) for pos, count in counts.items() if count >= minimum),
            key=lambda row: (-row[0], row[1]))
        for _count, pos in ranked_roots[:MAX_POOL_CANDIDATES]:
            positions.setdefault(pos, "root")

    return positions


def _retrieve_extra(query, index, existing_ids, eligible, snapshot, query_view, trained, positions=None, pool=None):
    """Return plausible additional candidates missed by the old rule union."""
    items = index.get("items") or []
    if not items:
        return []
    if pool is None:
        names = tuple(str(card.get("name") or "") for card in items)
        pool = _build_catalog_pool(names, snapshot)
    types = pool["types"]
    norms = pool["norms"]
    roots = pool["roots"]

    if positions is None:
        positions = _wide_positions(query_view, snapshot, pool)

    from types import SimpleNamespace
    scored = []
    for pos, source in positions.items():
        card = items[pos]
        if card.get("service") or is_service_name(card.get("name") or ""):
            continue
        identity = card.get("id") or card.get("name")
        if identity in existing_ids:
            continue
        other = SimpleNamespace(type_id=types[pos], norm=norms[pos])
        type_prox = 0.0
        if query_view.type_id and other.type_id:
            type_prox, _, _ = af._type_relation(query_view, other, snapshot)
        token_cov = _quick_lexical(query_view, roots[pos])
        char_sim = 0.0
        if query_view.norm and other.norm:
            from rapidfuzz import fuzz
            char_sim = fuzz.token_set_ratio(query_view.norm, other.norm) / 100.0
        graph_link = af._graph_pair(query_view.norm, query_view.raw, other.norm, snapshot)[0]
        unrelated_type = bool(
            query_view.type_id and other.type_id and type_prox == 0 and not graph_link)
        # Extras are optional additions to the old rule/graph union, so use a
        # high-precision lexical gate.  Type relation alone or shared digits
        # are not enough: "PPR фильтр 32" must not pull an oil filter and
        # "полусгон 50" must not pull any item containing 50.
        same_or_related = type_prox >= 0.38 or graph_link
        if unrelated_type:
            # Strong product phrase overlap (e.g. "Полотно для электролобзика
            # по металлу") outweighs a different parsed type; the 0.80 extra
            # probability gate still filters false candidates.
            if token_cov < 0.50 or char_sim < 0.60:
                continue
        elif same_or_related:
            if token_cov < 0.60 and char_sim < 0.75:
                continue
        else:
            # Unknown/weakly related types need both strong lexical evidence:
            # a shared generic adjective or a numeric coincidence is not enough.
            if token_cov < 0.60 or char_sim < 0.72:
                continue
        scored.append((source, type_prox, token_cov, char_sim, pos))
    # Keep the most promising extras; the ranker still decides whether any is
    # good enough to pass the calibrated probability threshold.
    scored.sort(key=lambda row: (-(row[1] + row[2] + row[3]), row[4]))
    selected = []
    for source, type_prox, token_cov, char_sim, pos in scored:
        card = items[pos]
        if eligible and not eligible(card):
            continue
        if conflicting_use(query, card.get("name") or ""):
            continue
        selected.append(card)
        if len(selected) >= MAX_POOL_CANDIDATES:
            break
    return selected


def _score_card(query, card, snapshot, query_view, views_by_name, trained,
                receipt_price=None, required_quantity=None):
    target_view = views_by_name.get(card.get("name")) or af.product_view(card.get("name") or "", snapshot)
    values = af.pair_features(
        query, card.get("name") or "", snapshot,
        receipt_price=receipt_price, accounting_price=card.get("accounting_price"),
        unit=card.get("unit"), query_view=query_view, target_view=target_view)
    probability, parts = predict(values, trained)
    items = contribution_items(values, parts, trained)
    return probability, items, values


def fallback_probabilities(query, cards, *, snapshot=None, receipt_price=None):
    """Score lower-priority old rule/graph fallbacks for invoice-wide assignment.

    These cards are below the admission threshold (otherwise they would be in
    ``rerank`` output), but their calibrated probabilities still give a much
    more meaningful cross-row preference than raw old similarity scores when
    several similar receipt rows compete for the same few stock cards.
    """
    trained = model()
    if not trained or not cards:
        return {}
    try:
        snapshot = snapshot or knowledge.version()
        canonical = lookup_name(query)
        query_view = af.product_view(canonical, snapshot)
        result = {}
        for card in cards:
            name = card.get("name") or ""
            target_view = af.product_view(name, snapshot)
            values = af.pair_features(
                canonical, name, snapshot,
                receipt_price=receipt_price, accounting_price=card.get("accounting_price"),
                unit=card.get("unit"), query_view=query_view, target_view=target_view)
            probability, _parts = predict(values, trained)
            if probability is not None:
                result[card.get("id") or name] = round(probability, 4)
        return result
    except (ValueError, KeyError, TypeError, ArithmeticError, OSError):
        logging.exception("Analog ranker fallback scoring failed")
        return {}


def warmup():
    """Pre-build the retrieval pool and model caches before the first receipt."""
    if not enabled() or not model():
        return False
    try:
        from . import catalog_1c as catalog
        index = catalog.catalog()
        if index.get("stock_source") == "json_error":
            return False
        names = tuple(str(card.get("name") or "") for card in index.get("items") or [])
        if not names:
            return False
        if not knowledge.FILE.exists():
            from .hybrid_search import warmup as warmup_stock
            warmup_stock(names)
            return True
        _build_catalog_pool(names, knowledge.version())
        return True
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        logging.exception("Analog ranker warmup failed")
        return False


STAGE_LABELS = {
    1: "Поиск по виду товара и указанному материалу",
    2: "Поиск по виду товара без ограничения по материалу",
    3: "Расширенный поиск по связанным категориям и названию",
}


def enough_options(cards, limit=MAX_RESULTS):
    from .invoice_identity import product_keys
    seen = set()
    count = 0
    for card in cards:
        keys = product_keys(card)
        if keys and seen.isdisjoint(keys):
            count += 1
        seen.update(keys)
        if count >= min(limit, MIN_CLOSE_OPTIONS):
            return True
    return False


def _candidate_stages(query, index, base, eligible, snapshot, view, trained):
    """Delay full-catalog fuzzy retrieval until narrow options are exhausted."""
    cards = index.get("items") or []
    pool = _build_catalog_pool(tuple(str(c.get("name") or "") for c in cards), snapshot)
    positions = {1: {}, 2: {}}
    known = {1: [], 2: [], 3: []}
    excluded = {c.get("id") or c.get("name") for c in base}

    def level(name):
        materials = af._family_matches(name.casefold(), af._MATERIAL_PATTERNS)
        return 1 if view.materials and view.materials & materials else 2

    for card in base:
        name = card.get("name") or ""
        target = af.product_view(name, snapshot)
        known[level(name) if target.type_id == view.type_id else 3].append(card)
    for pos in pool["by_type"].get(view.type_id, ()):
        positions[level(cards[pos].get("name") or "")][pos] = "type"
    for step in (1, 2, 3):
        if step < 3 and not positions[step] and not known[step]:
            continue
        if step == 3:
            candidates = _wide_positions(view, snapshot, pool)
            for group in positions.values():
                for pos in group:
                    candidates.pop(pos, None)
        else:
            candidates = positions[step]
        extra = _retrieve_extra(query, index, excluded, eligible, snapshot, view, trained, candidates, pool)
        excluded.update(c.get("id") or c.get("name") for c in extra)
        yield step, known[step], extra


def rerank(query, index, existing, *, eligible=None, receipt_price=None, required_quantity=None,
           retrieve=True, limit=MAX_RESULTS, threshold=None, exclude_conflicts=True):
    """Expand, rerank and explain candidates. Returns an empty list on any failure.

    ``existing`` is the old rule/graph candidate list; every candidate is still
    filtered by ``eligible`` (stock/occupied buttons/units) and conflicting-use
    safety checks before scoring.
    """
    if not enabled():
        return existing
    trained = model()
    if not trained or index.get("stock_source") == "json_error" or not query:
        return existing
    canonical = lookup_name(query)
    if is_service_name(query) or is_service_name(canonical):
        return existing
    try:
        from . import document_graph as graph
        existing_graph = graph.expand(canonical, index, list(existing), eligible)
        snapshot = knowledge.version()
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        logging.exception("Analog ranker preprocessing failed")
        return existing
    query_view = af.product_view(canonical, snapshot)
    # Drop conflicting-use candidates early: they are never valid analogs.
    base = []
    seen = set()
    for card in existing_graph:
        if card.get("service") or is_service_name(card.get("name") or ""):
            continue
        identity = card.get("id") or card.get("name")
        if identity in seen:
            continue
        if exclude_conflicts and conflicting_use(query, card.get("name") or ""):
            continue
        if eligible and not eligible(card):
            continue
        seen.add(identity)
        base.append(card)
    cutoff = trained["threshold"] if threshold is None else threshold
    passed = []
    stages = (_candidate_stages(query, index, base, eligible, snapshot, query_view, trained)
              if retrieve and query_view.type_id else
              [(0, base, _retrieve_extra(query, index, seen, eligible, snapshot, query_view, trained)
                if retrieve else [])])
    for level, known, extra in stages:
        for card in known + extra:
            try:
                probability, items, values = _score_card(
                    query, card, snapshot, query_view, {}, trained,
                    receipt_price=receipt_price, required_quantity=required_quantity)
            except (ValueError, KeyError, TypeError, ArithmeticError):
                logging.exception("Analog ranker scoring failed")
                continue
            identity = card.get("id") or card.get("name")
            required = cutoff if identity in seen else max(cutoff, EXTRA_MIN_PROBABILITY)
            if not math.isfinite(probability) or probability < required:
                continue
            heuristic = values[af.FEATURES.index("heuristic_score")]
            if level:
                card = dict(card, search_level=level,
                            reasons=[STAGE_LABELS[level], *(card.get("reasons") or [])])
            passed.append((probability, raw_logit(values, trained), heuristic, card, items, values))
        if level and enough_options((row[3] for row in passed), limit):
            break
    # The calibrated probability decides whether a candidate is admitted, but
    # sigmoid saturates many strong candidates at 1.0.  Within the same
    # probability bucket, prefer candidates with fewer identity conflicts and
    # closer documentary attributes instead of rewarding a shorter catalog
    # name (which would put e.g. a 10 mm drill above a closer 4 mm one).
    # Raw logit, old documentary score and name keep ordering deterministic.
    conflict_features = ("type_conflict", "measure_conflict", "pack_conflict",
                         "attr_conflict", "brand_conflict", "color_conflict",
                         "material_conflict", "unit_conflict")

    def rank_key(row):
        probability, logit, heuristic, card, items, values = row
        feature = af.feature_dict(values)
        conflicts = sum(feature[name] for name in conflict_features)
        return (round(conflicts, 4), -feature["purpose_match"],
                -feature["dimension_closeness"], -feature["measure_closeness"],
                -feature["numbers_containment"], -feature["attr_similarity"],
                -feature["heuristic_score"], -logit,
                -float(card.get("score") or 0.0), card.get("name") or "")

    def confidence_band(probability):
        # Sigmoid saturates; treat all near-certain candidates (>= 0.99) as one
        # band so conflicts and attribute closeness decide order instead of
        # 0.999 vs 1.0.  Candidates below 0.99 (e.g. 0.95 vs 0.999) keep their
        # calibrated probability order.
        return 1.0 if probability >= 0.99 else round(probability, 3)

    passed.sort(key=lambda row: (row[3].get("search_level", 0), -confidence_band(row[0]), rank_key(row)))
    result = []
    for probability, _logit, heuristic, card, items, _values in passed[:limit]:
        result_card = dict(card)
        reasons = _reason_lines(items, probability)
        original_reasons = list(card.get("reasons") or [])
        # Preserve the continuous documentary score for the existing API/UI
        # contract; the calibrated ranker probability is exposed separately.
        try:
            documentary_score = float(card.get("score"))
            if not math.isfinite(documentary_score):
                raise ValueError
        except (TypeError, ValueError):
            documentary_score = probability * 100.0
        # Keep documentary graph/rule explanations after the ranker evidence.
        result_card.update({
            "score": round(documentary_score, 2),
            "analog_probability": round(probability, 4),
            "heuristic_score": round(heuristic * 100.0, 2),
            "requires_review": True,
            "origin": card.get("origin") or "name_fallback",
            "match_method": card.get("match_method") or "functional_analog",
            "ranker": trained["name"],
            "ranker_reasons": reasons,
            "ranker_contributions": items,
            "reasons": [f"Ранжированный документальный аналог · вероятность {probability * 100:.0f}%",
                        *reasons, *[r for r in original_reasons if r not in reasons]],
        })
        result.append(result_card)
    return result
