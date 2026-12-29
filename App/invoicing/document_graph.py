"""Reviewed one-hop documentary relations. No 1C codes or stock are cached."""
import json
import logging
import os
import re
from functools import lru_cache
from pathlib import Path

from . import product_knowledge as knowledge

FILE = Path(__file__).with_suffix(".json")


def validate(data, types):
    if data.get("version") != 1 or not isinstance(data.get("nodes"), dict):
        raise ValueError("Unsupported document graph")
    nodes = data["nodes"]
    for key, node in nodes.items():
        if node.get("measure") not in {None, "мм", "Вт", "л", "мл", "DN"}:
            raise ValueError("Unknown measurement " + key)
        if node.get("replace_default"):
            re.compile(node["replace_default"])
        if re.fullmatch(r"T\d+", key) and key not in types:
            raise ValueError("Unknown product type " + key)
        if not node["label"] or not node["pattern"] or re.search(node["pattern"], ""):
            raise ValueError("Invalid concept " + key)
        for dest, weight in node["links"].items():
            if dest not in nodes or dest == key or type(weight) is not int or not 0 < weight < 100:
                raise ValueError(f"Invalid relation {key} -> {dest}")
    return nodes


@lru_cache(maxsize=2)
def _load(path, modified, size, snapshot):
    types = {t["type_id"] for t in knowledge.load(snapshot)["types"]}
    nodes = validate(json.loads(path.read_text("utf-8-sig")), types)
    for node in nodes.values():
        node["match"] = re.compile(node["pattern"]).search
        node["skip"] = re.compile(node.get("exclude", r"(?!)")).search
    return nodes


def normalized(name):
    return " ".join(name.casefold().replace("ё", "е").split())


def matches(node, text):
    return node["match"](text) and not node["skip"](text)


def measure(text, field):
    patterns = {
        "мл": r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:мл|ml)\b",
        "л": r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:л|l|литр\w*)\b",
        "Вт": r"(?<![\d.])(\d+(?:\.\d+)?)\s*(?:вт|w)\b",
        "мм": r"(?:ø\s*|\bdsm(?:\d{2}-)?)(\d{1,3})(?!\d)|(?<!\d)(\d{1,3}(?:\.\d+)?)\s*(?:мм|mm)\b",
        "DN": r"(?:ø\s*|dn\s*)(\d{1,3})\b|(?<!\d)(\d{2,3})\s*[хx]",
    }
    m = re.search(patterns[field], text.replace(",", "."))
    if m:
        return float(next(g for g in m.groups() if g))
    if field == "DN":
        m = re.search(r'(?<!\d)(1/2|3/4|1|2)"', text)
        if m:
            return {"1/2": 15, "3/4": 20, "1": 25, "2": 50}[m[1]]


def _rank(query, cards, eligible, nodes, snapshot):
    text = normalized(query)
    source = next((key for key, node in nodes.items() if node["links"] and matches(node, text)), None)
    if not source:
        card = knowledge.source_card(query, snapshot) or {}
        profile = card.get("search_profile", {})
        tid = profile.get("type_id")
        if (nodes.get(tid, {}).get("from_card") and normalized(card["GoodName"]) == text
                and profile.get("type_source") in {"catalog_title", "reviewed_family", "name_parser"}
                and not profile.get("needs_type_review") and not nodes[tid]["skip"](text)):
            source = tid
    if not source:
        return []
    node = nodes[source]
    links = {source: 100, **node["links"]}
    field = node.get("measure")
    required = measure(text, field) if field else None
    ranked = []
    for card in cards:
        if card.get("service") or not card.get("id"):
            continue
        name = normalized(card["name"])
        dest = next((key for key in links if matches(nodes[key], name)), None)
        if dest is None or (eligible and not eligible(card)):
            continue
        score = links[dest]
        reasons = [f'Документальная связь: {node["label"]} → {nodes[dest]["label"]} (вес {score})']
        if dest == "sanitarySeal":
            reasons.append("Слабый аналог по герметизации. Не замена резьбовой ленте.")
        if source == "T0349" and dest == "T0639":
            reasons.append("Сварочная проволока вместо электрода. Другой способ сварки.")
        if source == "bindingWire" and dest == "T0639":
            reasons.append("Сварочная проволока вместо вязальной. Разное назначение.")
        if source == "dinNeutral":
            spec = re.search(r"шни-6[хx]9-(\d+)", text)
            if spec and re.search(rf"шни-6[хx]9-{spec[1]}\b", name):
                score += 4
        if source == "hacksawBlade" and "сиб" in text and "сибртех" in name:
            score += 4
        actual = measure(name, field) if required else None
        if actual:
            score -= (48 if field == "DN" else 25) * abs(required - actual) / max(required, actual)
            reasons.append(f"{required:g} → {actual:g} {field}")
        elif required:
            score -= 12
            reasons.append(f"Проверить размерность: {required:g} {field}")
        if source == "T0098" and "dsm" in text and "dsm" in name:
            score += 4
        if field == "мл" and "белый" in text and "белый" in name:
            score += 4
        if source in ("drain", "corrugated") and "орио" in text and "орио" in name:
            score += 4
        if name == text:
            score = 100
        else:
            score = min(99, score * 0.95)
        ranked.append(dict(card, score=round(score, 2), graph_source=source, graph_target=dest,
                           graph_weight=links[dest], match_method="functional_analog", requires_review=True,
                           origin="name_fallback", reasons=reasons))
    return sorted(ranked, key=lambda c: -c["score"])


def expand(query, index, existing, eligible=None, *, default_only=False):
    """Preserve existing exact/family ranking, promote a closer concept, append alternatives."""
    if any(os.getenv(flag, "1").lower() in {"0", "false", "off"}
           for flag in ("INVOICE_DOCUMENT_GRAPH", "INVOICE_V5_FALLBACK", "INVOICE_FUNCTIONAL_ANALOGS")):
        return existing
    try:
        stat = FILE.stat()
        snapshot = knowledge.version()
        nodes = _load(FILE, stat.st_mtime_ns, stat.st_size, snapshot)
        replace = bool(existing) and any(
            node.get("replace_default") and matches(node, normalized(query))
            and re.search(node["replace_default"], normalized(existing[0]["name"]))
            for node in nodes.values()
        )
        if default_only and not replace:
            return existing
        extra = _rank(query, index["items"], eligible, nodes, snapshot)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, re.error):
        logging.exception("Document graph unavailable")
        return existing
    if not extra or not existing:
        return extra or existing
    seen = {c.get("id") for c in existing}
    prior = next((c for c in extra if c["id"] == existing[0].get("id")), None)
    if prior and extra[0]["id"] == prior["id"]:
        return existing + [c for c in extra if c["id"] not in seen]
    if (replace and not prior) or (prior and extra[0]["score"] > prior["score"] + 3):
        graph_ids = {c["id"] for c in extra}
        return extra + [c for c in existing if c.get("id") not in graph_ids]
    return existing + [c for c in extra if c["id"] not in seen]

