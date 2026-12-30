"""Reusable category paths and bounded preferences learned only from confirmed cases."""
import json
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

from . import product_knowledge as knowledge
from .learned_mapping import TRAINING_DIR
from .product_terms import lookup_name

FILE = Path(__file__).with_name("document_categories.json")


def common_depth(left, right):
    depth = 0
    for a, b in zip(left, right):
        if a != b:
            break
        depth += 1
    return depth


@lru_cache(maxsize=2)
def hierarchy(snapshot, modified):
    paths = {}
    counts = {}
    data = knowledge.load(snapshot)
    for card in data["products"]:
        profile = card.get("search_profile", {})
        if profile.get("needs_type_review") or profile.get("type_source") == "name_and_folder_candidate_only":
            continue
        path = tuple(card.get("category_path", [])[1:4])
        if path and profile.get("type_id"):
            counts.setdefault(profile["type_id"], Counter())[path] += 1
    for tid, votes in counts.items():
        total = sum(votes.values())
        for depth in (3, 2, 1):
            prefixes = Counter()
            for path, count in votes.items():
                prefixes[path[:depth]] += count
            prefix, count = prefixes.most_common(1)[0]
            if count >= 2 and count / total >= 0.7:
                paths[tid] = prefix
                break
    for item in data["types"]:
        if item.get("ai_category_path"):
            paths.setdefault(item["type_id"], tuple(item["ai_category_path"]))
    rules = []
    for row in json.loads(FILE.read_text("utf-8-sig")):
        path = tuple(row["path"])
        for tid in row.get("types", []):
            paths[tid] = path
        if row.get("pattern"):
            rules.append((re.compile(row["pattern"], re.I), path))
    return paths, rules


@lru_cache(maxsize=32768)
def category(name, snapshot, modified):
    paths, rules = hierarchy(snapshot, modified)
    canonical = lookup_name(name)
    for pattern, path in rules:
        if pattern.search(canonical):
            return path
    desc = knowledge._describe(canonical, snapshot)
    return paths.get(desc[0], ()) if desc else ()


def path_for(name):
    try:
        return category(name, knowledge.version(), FILE.stat().st_mtime_ns)
    except (OSError, KeyError, ValueError, TypeError, AttributeError, re.error):
        return ()


def confirmed_examples(model):
    """Store only manually selected rows at explicit training time, never implicit rejects."""
    examples = []
    for row in model["generation"]["items"]:
        key = str(row["row_id"])
        if row.get("service") or row.get("match_status") != "manual" or key not in model["selections"]:
            continue
        left, right = path_for(row["source_name"]), path_for(row["name"])
        if left and right:
            examples.append(dict(row=key, source=row["source_name"], choice=row["name"],
                                 source_path=left, target_path=right,
                                 candidates=[o.get("name") for o in model.get("candidates", {}).get(key, {}).get("items", [])]))
    return examples


@lru_cache(maxsize=8)
def _votes(files, database):
    votes = Counter()
    for file, _ in files:
        try:
            case = json.loads(file.read_text("utf-8-sig"))
            if (case.get("database_id") != database or not case.get("training_ready")
                    or not case.get("confirmation", {}).get("links_checked")):
                continue
            votes.update({(tuple(e["source_path"]), tuple(e["target_path"]))
                          for e in case.get("confirmed_categories", [])})
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            continue
    return votes


def preferences(database):
    try:
        return _votes(tuple(sorted((p, p.stat().st_mtime_ns) for p in TRAINING_DIR.glob("case_*/expected.json"))), database)
    except OSError:
        return Counter()


def rank(query, candidates, database=None):
    if not candidates:
        return []
    left = path_for(query)
    votes = preferences(database) if left else {}
    result = []
    ranked_count = max(1, sum(1 for card in candidates
                               if "analog_probability" in card or "fallback_probability" in card))
    ranked_pos = 0
    for pos, card in enumerate(candidates):
        right = path_for(card["name"]) if left else ()
        depth = common_depth(left, right)
        proximity = 2 * depth / (len(left) + len(right)) if depth else 0
        evidence = votes.get((left, right), 0) if min(len(left), len(right)) >= 3 else 0
        prior = float(card.get("score") or 0)
        if "analog_probability" in card or "fallback_probability" in card:
            # The learned ranker already ordered the candidates by calibrated
            # confidence band, conflicts and attribute closeness.  Keep that
            # order authoritative: old graph scores, original positions and
            # category priors must not promote a lower-ranked analog above it.
            # Admitted cards (probability >= threshold) weight 108.7..115,
            # lower-priority old fallbacks 106..108.7.  The whole range stays
            # below direct product_matcher hits (110 + score) and exact-name
            # matches (250) while remaining above old rule/graph scoring.
            probability = float(card.get("analog_probability",
                                         card.get("fallback_probability")) or 0)
            band = 1.0 if probability >= 0.99 else round(probability, 3)
            position_tie = 1 - ranked_pos / ranked_count
            weight = 106 + 8.9 * band + 0.09 * position_tie
            ranked_pos += 1
        else:
            # Blend the shared ranker's evidence with the original graph/rule order.
            confidence = 100 * prior / 100
            weight = .45 * confidence + .35 * prior + 10 / (1 + pos) + 10 * proximity + min(5, evidence)
        reasons = list(card.get("reasons", []))
        if depth:
            reasons.append("Общая категория: " + " / ".join(left[:depth]))
        if evidence:
            reasons.append(f"Подтверждений связи категорий: {evidence}")
        result.append(dict(card, allocation_score=round(weight, 4), reasons=reasons))
    return sorted(result, key=lambda c: -c["allocation_score"])



_CHUCK = re.compile(r"\bпатрон\b.*(?:дрел|самозажим|быстрозажим|сверлил)|(?:сверлильн|быстрозажим|самозажим)\w*\s+патрон\b", re.I)
_DRIVER = re.compile(r"^(?:аккумуляторн\w+\s+)?шурупов[её]рт\b.*(?:аккум|\d+\s*[вv]\b)|^аккумуляторн\w+\s+шурупов[её]рт", re.I)


def tool_query(query):
    return _CHUCK.search(query) or _DRIVER.search(query)


def tool_options(query, index, eligible):
    if not tool_query(query):
        return None
    chuck = _CHUCK.search(query)
    size = re.search(r"\b(\d+)\s*мм\b" if chuck else r"\b(\d+)\s*[вv]\b", query, re.I)
    options = []
    for card in index.get("items", []):
        name = card["name"].casefold().replace("ё", "е")
        reasons = []
        if chuck:
            if "патрон" not in name or re.search(r"патрон\s+(?:пт|[еe]\d)|предохранител", name):
                continue
            if re.match(r"^(?:ударная |электро)?дрель\b", name):
                score = 24
                reasons.append("В 1С дрель в сборе → требуется отдельный патрон")
            elif _CHUCK.search(name) or re.match(r"^патрон\s+\d+.*мм", name):
                score = 86
            else:
                continue
            unit = "мм"
        else:
            if "шуруповерт" not in name or "аккум" not in name or not re.search(r"\b(?:дрель[- ]|аккумуляторн\w+ )шуруповерт", name):
                continue
            if re.search(r"\b(?:для|ремкомплект|зарядное|аккумулятор)\b", name):
                continue
            score, unit = 74, "[вv]"
        if eligible and not eligible(card):
            continue
        if size:
            if re.search(r"(?<!\d)" + size[1] + r"\s*" + unit + r"\b", name):
                score += 12
            else:
                reasons.append(f"Значение {size[0]} не подтверждено")
        options.append(dict(card, score=score, reasons=reasons, requires_review=True,
                            match_method="functional_analog", origin="name_fallback"))
    return sorted(options, key=lambda x: -x["score"]) if chuck or options else None
