"""Read-only name suggestions. Each catalog card keeps its own identity."""
import json
import logging
import os
import re
import unicodedata
from collections import defaultdict
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from . import product_knowledge as knowledge


def normalize(name):
    text = unicodedata.normalize("NFKC", name).casefold().replace("ё", "е")
    text = re.sub(r"(?<=\d),(?=\d)", ".", text)
    text = re.sub(r"(?<=\d)\s*[хx*×]\s*(?=\d)", "×", text)
    text = re.sub(r"\b(вн|нар)\.?\s*р\b", r"\1 р", text)
    return " ".join(re.findall(r"\w+(?:[./-]\w+)*|[°×Øø]", text))


@lru_cache(maxsize=1)
def rules():
    data = json.loads(Path(__file__).with_name("name_rules.json").read_text("utf8"))
    phrases = defaultdict(set)
    for entity, aliases in data["entities"].items():
        for alias in [entity, *aliases]:
            phrase = normalize(alias)
            if phrase:
                phrases[phrase].add(entity)
    return data, phrases, max(len(p.split()) for p in phrases)


def entity_of(text):
    _, phrases, longest = rules()
    if re.match(r"автомат\s+(?:[bcвсd]\d+|\d+\s*[аaрpф])\b", text):
        return "автоматический выключатель"
    words = text.split()
    for i, word in enumerate(words):
        if word == "для":
            break
        for size in range(min(longest, len(words)-i), 0, -1):
            found = phrases.get(" ".join(words[i:i+size]))
            if found:
                return next(iter(found)) if len(found) == 1 else None
    return None


PIPE = {"муфта", "муфта разъемная", "тройник", "отвод", "труба", "переходник", "заглушка",
        "переход канализационный редукционный"}
UNITS = {"кг": ("масса, г", 1000), "г": ("масса, г", 1),
         "л": ("объём, мл", 1000), "мл": ("объём, мл", 1),
         "вт": ("мощность, Вт", 1), "квт": ("мощность, Вт", 1000),
         "в": ("напряжение, В", 1), "а": ("ток, А", 1), "к": ("температура, К", 1)}


@lru_cache(maxsize=32768)
def profile(name, entity_hint=None):
    text = normalize(name)
    entity = entity_hint or entity_of(text)
    data = rules()[0]
    for alias, value in data["synonyms"].items():
        text = re.sub(rf"\b{re.escape(alias)}\b", value, text)
    text = re.sub(r"\bполипропилен\w*", "ppr", text)
    if not entity:
        entity = entity_of(text)
    if not entity:
        return None, {}
    fields = defaultdict(set)
    def collect(key, pattern):
        fields[key].update(re.findall(pattern, text))
    collect("бренд", data["brands"])
    collect("цвет", r"\b(сер|бел|черн|красн|син|зелен|желт|коричнев)(?:ый|ая|ое|ые|яя|ий|ее|ого|ой)\b")
    collect("материал", r"\b(ppr|pvc|пнд|латун|сталь|нейлон|металлопластик)(?:ная|ный|ное|ь|овая|овый)?\b")
    collect("размер", r"\b\d+(?:\.\d+)?(?: × \d+(?:\.\d+)?)+(?![\d.])")
    collect("модель", r"\b[a-zа-я]{2,}-\d+[\w-]*\b")
    for number, unit in re.findall(r"\b(\d+(?:\.\d+)?)\s*(кг|г|мл|л|квт|вт|в|а|к)\b", text):
        key, factor = UNITS[unit]
        fields[key].add(format((Decimal(number)*factor).normalize(), "f"))
    if entity in PIPE:
        collect("резьба", r"\b(?:вр|нр)\b")
        collect("дюймы", r"\b\d+/\d+\b")
        collect("угол", r"\b(\d+)\s*°")
        if entity == "отвод" and not fields["угол"]:
            collect("угол", r"\b(30|45|67|87|90)\s*град\w*\b")
        if not fields["размер"]:
            collect("диаметр", r"(?:\b[dд]|ø)\s*(\d+)(?:\s*мм)?\b")
            if not fields["диаметр"]:
                collect("размер, мм", r"\b(\d+)\s*мм\b")
                if len(fields["размер, мм"]) == 1 and entity != "труба":
                    fields["диаметр"] = fields.pop("размер, мм")
                elif entity in {"отвод", "муфта", "тройник"} and fields["материал"] and not fields["размер, мм"]:
                    bare = re.findall(r"(?<![./])\b(\d+)\b(?![./]|\s*(?:°|град|мм|см|м\b))", text)
                    if len(bare) == 1 and bare[0] in {"16","20","25","32","40","50","63","75","90","110"}:
                        fields["диаметр"].add(bare[0])
    else:
        collect("мм", r"(?<!× )\b(\d+(?:\.\d+)?)\s*мм\b")
    if entity == "автоматический выключатель":
        for curve, amps in re.findall(r"\b([bcвсd])(\d+)\b", text):
            fields["кривая"].add(curve.translate(str.maketrans("вс", "bc")))
            fields["ток, А"].add(amps)
        collect("полюса", r"\b([1-4])\s*[pрп]\b")
    if entity in {"провод", "кабель"}:
        collect("марка", r"\b(?:ввг[\w-]*|пвс|шввп|nym|сип[\w-]*)\b")
    if entity == "лампа":
        collect("цоколь", r"\b(?:e|е|gu|g)\d+\b")
    collect("исполнение", r"\b(?:переходн|ремонтн|углов|разъемн|акрилов|силиконов|алкидн)\w*")
    # Preserve unparsed numbers as a guard against different sizes or series.
    rest = re.sub(r"\b\d+(?:\.\d+)?\s*(?:кг|г|мл|л|квт|вт|в|а|к)\b", "", text)
    if entity == "автоматический выключатель":
        rest = re.sub(r"\b[bcвсd]\d+\b", "", rest)
    fields["числа"].update(re.findall(r"\d+(?:\.\d+)?", rest))
    return entity, {k: frozenset(v) for k,v in fields.items() if v}


@lru_cache(maxsize=4)
def index_names(names):
    groups = defaultdict(list)
    for pos, name in enumerate(names):
        entity, fields = profile(name)
        if entity:
            groups[entity].append((pos, fields))
    return dict(groups)


def _legacy(query, index, *, force=False):
    if not force and os.getenv("INVOICE_NAME_FALLBACK", "1").lower() in {"0", "false", "off"}:
        return []
    if not query or index.get("stock_source") == "json_error":
        return []
    try:
        entity, source = profile(query)
        if not entity or not source:
            return []
        cards = index["items"]
        groups = index_names(tuple(card["name"] for card in cards))
        results = []
        for pos, target in groups.get(entity, ()):
            common = source.keys() & target.keys()
            if any(source[k] != target[k] for k in common):
                continue
            evidence = common - {"числа"}
            if not evidence or (evidence <= {"бренд", "цвет", "материал", "исполнение"}
                                and ("числа" not in common or len(evidence) < 2)):
                continue
            weights = {"числа": 1, "цвет": 1, "бренд": 2, "материал": 2, "модель": 6}
            def weight(keys):
                return sum(weights.get(k, 4) for k in keys)
            score = round(100 * weight(common) / weight(source.keys() | target.keys()), 1)
            reasons = [entity] + [f"{k} — {', '.join(sorted(source[k]))}" for k in sorted(evidence)]
            results.append(dict(cards[pos], score=score, reasons=reasons,
                                origin="name_fallback", match_method="name_fallback"))
        return sorted(results, key=lambda item: -item["score"])
    except Exception:
        logging.exception("Optional semantic name search failed")
        return []


@lru_cache(maxsize=2)
def _vocabulary(version):
    data = knowledge.load(version)
    types, resolved = data['types'], data['resolved']
    labels = {t["type_id"]: t["canonical_term"] for t in types}
    phrases, known = defaultdict(set), defaultdict(set)
    for t in types:
        terms = [t["canonical_term"], *t.get("aliases", ())]
        # Extract only whole literal alternatives from the V5 catalog rules.
        # Never strip qualifiers from a regex (e.g. the dimensions of «зонтик»).
        for pattern in t.get("patterns", ()):
            prefix, suffix = r"(?<!\w)(?:", r")(?![а-яa-z])"
            if pattern.startswith(prefix) and pattern.endswith(suffix):
                body = pattern[len(prefix):-len(suffix)]
                if re.fullmatch(r"[а-яёa-z -]+(?:\|[а-яёa-z -]+)*", body):
                    terms.extend(body.split("|"))
        for s in terms:
            # Regex fragments in older alias lists are not literal synonyms.
            if len(s) >= 3 and re.fullmatch(r"[\w /-]+", s):
                phrases[normalize(s)].add(t["type_id"])
    for row in resolved:
        if row.get("type_id") in labels and row.get("classification_confidence") != "low":
            known[normalize(row["name"])].add(row["type_id"])
    return labels, phrases, known, max(len(s.split()) for s in phrases)


@lru_cache(maxsize=65536)
def _knowledge_profile(name, version):
    labels, phrases, known, longest = _vocabulary(version)
    text = normalize(name)
    if re.match(r"^зонтик 10 × \d+\b", text):
        text = text.replace("зонтик", "тарельчатый дюбель", 1)
    words = text.split()
    ids = known.get(text)
    spans = []
    i = 0
    while i < len(words):
        for size in range(min(longest, len(words)-i), 0, -1):
            found = phrases.get(" ".join(words[i:i+size]))
            if found:
                if i and words[i-1] == "для" and not spans:
                    return None
                spans.append((i, i+size, found))
                i += size
                break
        else:
            i += 1
    if not ids and spans:
        ids = spans[0][2]
    if not ids or len(ids) != 1:
        return None
    tid = next(iter(ids))
    if any(tid not in found for _, _, found in spans):
        return None
    rest = words.copy()
    for start, end, _ in reversed(spans):
        del rest[start:end]
    label = labels[tid]
    _, fields = profile(name, label)
    # Preserve unparsed model numbers, dimension order and units.
    numbers = tuple(re.findall(r"\d+(?:\.\d+)?", text))
    details = tuple(sorted(re.findall(r"[a-zа-я]+", " ".join(rest))))
    return tid, fields, numbers, details


@lru_cache(maxsize=4)
def _knowledge_index(names, version):
    groups = defaultdict(list)
    for pos, name in enumerate(names):
        info = _knowledge_profile(name, version)
        if info:
            tid, fields, numbers, details = info
            groups[tid, numbers].append((pos, fields, details))
    return groups


def _semantic(query, cards):
    version = knowledge.version()
    info = _knowledge_profile(query, version)
    if not info:
        return []
    tid, source, numbers, details = info
    label = _vocabulary(version)[0][tid]
    groups = _knowledge_index(tuple(c["name"] for c in cards), version)
    results = []
    for pos, target, other in groups.get((tid, numbers), ()):
        common = source.keys() & target.keys()
        if any(source[k] != target[k] for k in common):
            continue
        if details != other or not (numbers or common - {"числа", "цвет", "материал"}):
            continue
        if (source.keys() ^ target.keys()) & {
                "мощность, Вт", "напряжение, В", "ток, А", "размер", "резьба", "диаметр"}:
            continue
        reasons = [label, *sorted(details), *numbers]
        results.append(dict(cards[pos], score=90, reasons=reasons, origin="name_fallback",
                            match_method="semantic_knowledge", semantic_type_id=tid))
    return results


def analogs_enabled():
    return os.getenv("INVOICE_FUNCTIONAL_ANALOGS", "1").lower() not in {"0", "false", "off"}


def suggestions(query, index, *, force=False, eligible=None, analog_only=False, semantic_only=False,
                receipt_price=None, required_quantity=None):
    existing = _base_suggestions(query, index, force=force, eligible=eligible,
                                 analog_only=analog_only, semantic_only=semantic_only)
    if (not query or semantic_only or not analogs_enabled()
            or index.get("stock_source") == "json_error"
            or os.getenv("INVOICE_V5_FALLBACK", "1").lower() in {"0", "false", "off"}
            or (not force and os.getenv("INVOICE_NAME_FALLBACK", "1").lower() in {"0", "false", "off"})):
        return existing
    if not analog_only and (existing or index.get("stock_source") != "json"):
        return existing
    if not knowledge.FILE.exists():
        from .hybrid_search import search
        return search(query, index, existing, eligible, required_quantity)
    if not analog_only:
        return existing
    from . import analog_ranker
    from .document_categories import tool_options, rank
    special = tool_options(query, index, eligible)
    if special is not None:
        return rank(query, special, index.get("database_id"))
    from .document_graph import expand
    from .product_terms import is_service_name, lookup_name
    from .automatic_identity import conflicting_use
    if analog_ranker.enabled():
        ranked = analog_ranker.rerank(
            query, index, existing, eligible=eligible, receipt_price=receipt_price,
            required_quantity=required_quantity)
        if ranked:
            ranked = rank(query, ranked, index.get("database_id"))
            ranked.sort(key=lambda card: card.get("search_level", 0))
            if (all(card.get("search_level") in (1, 2) for card in ranked)
                    and analog_ranker.enough_options(ranked)):
                return ranked
            # Keep old rule/graph suggestions as lower-priority alternatives
            # below the calibrated top results.  Contested invoice rows still
            # need the documentary fallback (e.g. welding electrode -> wire,
            # cable lug JG-10 -> sleeve GM 10-5) even when the ranker's main
            # pass found a plausible analog, while new ranked hits stay first.
            # Only retain cards with a reviewed documentary graph link or a
            # substantive old similarity score: weak generic type-family
            # candidates (e.g. a 25 mm PPR coupling for "Полусгон 50", old
            # score 40.5, ranker probability 0.06) must stay rejected.
            graph_cards = expand(lookup_name(query), index, existing, eligible)
            seen = {card.get("id") or card.get("name") for card in ranked}
            append = []
            for card in graph_cards:
                identity = card.get("id") or card.get("name")
                if (identity in seen or card.get("service")
                        or is_service_name(card.get("name") or "")
                        or conflicting_use(query, card.get("name") or "")):
                    continue
                graph_link = any(str(reason).startswith("Документальная связь:")
                                 for reason in card.get("reasons") or ())
                try:
                    old_score = float(card.get("score") or 0.0)
                except (TypeError, ValueError):
                    old_score = 0.0
                if not graph_link and old_score < 45.0:
                    continue
                seen.add(identity)
                append.append(dict(card, requires_review=True))
            if append:
                probabilities = analog_ranker.fallback_probabilities(
                    query, append, receipt_price=receipt_price)
                for card in append:
                    identity = card.get("id") or card.get("name")
                    if identity in probabilities:
                        card["fallback_probability"] = probabilities[identity]
                return ranked + rank(query, append, index.get("database_id"))
            return ranked
    expanded = expand(lookup_name(query), index, existing, eligible)
    if analog_ranker.enabled():
        # Keep the old reviewed family/graph suggestions when the calibrated
        # ranker admitted nothing.  Re-scoring with threshold=0 resurrected
        # very weak pairs and replaced useful graph links.
        expanded = [
            dict(card, requires_review=True)
            for card in expanded
            if not card.get("service")
            and not is_service_name(card.get("name") or "")
            and not conflicting_use(query, card.get("name") or "")
        ]
    return rank(query, expanded, index.get("database_id"))


def _base_suggestions(query, index, *, force=False, eligible=None, analog_only=False, semantic_only=False):
    if not query or index.get("stock_source") == "json_error":
        return []
    if not force and os.getenv("INVOICE_NAME_FALLBACK", "1").lower() in {"0", "false", "off"}:
        return []
    from .product_terms import lookup_name, context_pattern, contextual_options
    query = lookup_name(query)
    pattern = context_pattern(query)
    if pattern and analog_only and analogs_enabled() and os.getenv("INVOICE_V5_FALLBACK", "1").lower() not in {"0", "false", "off"}:
        return [c for c in contextual_options(query, index["items"], pattern) if not eligible or eligible(c)]
    old = [] if analog_only else _legacy(query, index, force=force)
    if eligible:
        old = [c for c in old if eligible(c)]
    if old or os.getenv("INVOICE_V5_FALLBACK", "1").lower() in {"0", "false", "off"}:
        return old
    try:
        cards = index["items"]
        exact = [] if analog_only else [c for c in _semantic(query, cards) if not eligible or eligible(c)]
        if exact or semantic_only or not analogs_enabled():
            return exact
        snapshot = knowledge.version()
        preferred = [c for c in knowledge.family_options(query, cards, snapshot) if not eligible or eligible(c)]
        family = knowledge.reviewed_family(query, snapshot)
        if not force and family and family.get("require_target"):
            return preferred
        ranked = [c for c in knowledge.analogs(query, cards, snapshot) if not eligible or eligible(c)]
        if not ranked:
            ranked = knowledge.category_analogs(query, index, snapshot, eligible)
        elif all(c.get("expanded_profile") for c in ranked):
            try:
                prior = knowledge.category_analogs(query, index, snapshot, eligible)
            except FileNotFoundError:
                prior = []
            seen = {c.get('id') or c.get('code') for c in ranked}
            ranked.extend(c for c in prior if not (c.get('id') or c.get('code')) or
                          (c.get('id') or c.get('code')) not in seen)
            ranked.sort(key=lambda c: -c['score'])
        if preferred:
            keys = {c.get('id') or c['name'] for c in preferred}
            return preferred + [c for c in ranked if (c.get('id') or c['name']) not in keys]
        return ranked
    except FileNotFoundError:
        return []
    except (OSError, ValueError, KeyError, TypeError, AttributeError, re.error):
        logging.exception("Product dictionary unavailable")
        return []
