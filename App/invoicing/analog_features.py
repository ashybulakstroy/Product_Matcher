"""Feature extraction for the learned documentary-analog ranker.

All features are in [0, 1].  Evidence features are 0 when the evidence is
absent; penalty features are 1 when a conflict was found.  Stock availability
and service flags are deliberately NOT identity features: they are hard
filters applied before ranking, so warehouse leftovers cannot make an unrelated
card look like a better analog.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from functools import lru_cache

from rapidfuzz import fuzz

from . import product_knowledge as knowledge
from .name_fallback import normalize, profile
from .product_terms import lookup_name

FEATURES = (
    "same_type",
    "related_type",
    "type_proximity",
    "type_conflict",
    "same_category_branch",
    "purpose_group_match",
    "token_containment",
    "token_jaccard",
    "char_similarity",
    "char_partial",
    "char_wratio",
    "char_ngram",
    "exact_normalized",
    "model_token_overlap",
    "numbers_containment",
    "numbers_jaccard",
    "dimension_closeness",
    "measure_closeness",
    "measure_conflict",
    "pack_conflict",
    "attr_similarity",
    "attr_conflict",
    "purpose_match",
    "brand_match",
    "brand_conflict",
    "color_match",
    "color_conflict",
    "material_match",
    "material_conflict",
    "category_overlap",
    "graph_link",
    "graph_weight",
    "graph_size_closeness",
    "heuristic_score",
    "unit_match",
    "unit_conflict",
    "price_closeness",
)

FEATURE_LABELS = {
    "same_type": "Совпадает тип товара",
    "related_type": "Связанные типы товара",
    "type_proximity": "Близость типа товара",
    "type_conflict": "Несвязанный тип товара",
    "same_category_branch": "Общая ветка категории",
    "purpose_group_match": "Общее назначение типа",
    "token_containment": "Совпадение слов запроса",
    "token_jaccard": "Совпадение словаря слов",
    "char_similarity": "Символьное сходство названий",
    "char_partial": "Вхождение названия в название",
    "char_wratio": "Взвешенное сходство названий",
    "char_ngram": "Сходство фрагментов слов",
    "exact_normalized": "Названия совпадают после нормализации",
    "model_token_overlap": "Совпадение модели/артикула",
    "numbers_containment": "Совпадение чисел запроса",
    "numbers_jaccard": "Совпадение набора чисел",
    "dimension_closeness": "Близость размера (A×B)",
    "measure_closeness": "Близость объёма/массы/мощности",
    "measure_conflict": "Конфликт размера/фасовки",
    "pack_conflict": "Конфликт количества в упаковке",
    "attr_similarity": "Совпадение атрибутов",
    "attr_conflict": "Конфликт технических атрибутов",
    "purpose_match": "Совпадает назначение",
    "brand_match": "Совпадает бренд",
    "brand_conflict": "Разные бренды",
    "color_match": "Совпадает цвет",
    "color_conflict": "Разный цвет",
    "material_match": "Совпадает материал",
    "material_conflict": "Разный материал",
    "category_overlap": "Пересечение категорий",
    "graph_link": "Связь в проверенном документном графе",
    "graph_weight": "Вес связи документного графа",
    "graph_size_closeness": "Близость размера из графа",
    "heuristic_score": "Оценка прежних правил подбора",
    "unit_match": "Единица измерения согласуется с названием",
    "unit_conflict": "Единица измерения конфликтует с названием",
    "price_closeness": "Близость учётной цены 1С к цене чека",
}

FEATURE_HINTS = {
    "same_type": "тип {value}",
    "related_type": "тип {value}",
    "type_conflict": "другой несвязанный тип",
    "same_category_branch": "ветка категории",
    "purpose_group_match": "назначение типа",
    "token_containment": "{value:.0%} слов запроса",
    "char_similarity": "сходство {value:.0%}",
    "model_token_overlap": "модель/артикул",
    "numbers_containment": "{value:.0%} чисел запроса",
    "dimension_closeness": "размер A×B",
    "measure_closeness": "близость величины {value:.0%}",
    "measure_conflict": "размер/фасовка отличается",
    "pack_conflict": "количество в упаковке отличается",
    "attr_similarity": "атрибуты {value:.0%}",
    "attr_conflict": "технические атрибуты расходятся",
    "purpose_match": "назначение",
    "brand_match": "бренд",
    "brand_conflict": "другой бренд",
    "color_match": "цвет",
    "color_conflict": "другой цвет",
    "material_match": "материал",
    "material_conflict": "другой материал",
    "graph_link": "документная связь",
    "graph_weight": "вес {value:.0%}",
    "graph_size_closeness": "размер {value:.0%}",
    "heuristic_score": "прежние правила {value:.0%}",
    "unit_match": "единица измерения",
    "unit_conflict": "единица измерения",
    "price_closeness": "цена {value:.0%}",
}

_STOPWORDS = {
    "для", "по", "на", "из", "со", "под", "без", "или", "при", "над", "за", "до",
    "от", "шт", "мм", "см", "мл", "кг", "г", "л", "м", "уп", "в", "и", "с", "не",
    "ml", "mm", "professional", "профессионал", "серия", "модель", "цвет",
}

_ENDINGS = (
    "иями", "ями", "ами", "ого", "его", "ому", "ему", "ыми", "ими", "ой", "ей",
    "ый", "ий", "ая", "яя", "ое", "ее", "ые", "ие", "ов", "ев", "ах", "ях",
    "ом", "ем", "ую", "юю", "а", "я", "ы", "и", "у", "ю", "е", "о", "ь",
)

_NUMBER = re.compile(r"(\d+(?:[.,]\d+)?)([a-zа-яё]{0,4})", re.I)
_DIAMETER_NUMBER = re.compile(r"[øØ⌀](\d+(?:[.,]\d+)?)")
_FRACTION = re.compile(r"(\d+)/(\d+)")
_DIMENSION = re.compile(
    r"(?<![\d./])(\d+(?:[.,]\d+)?)\s*[×xх*]\s*(\d+(?:[.,]\d+)?)(?![\d./])")
_DIAMETER_MEASURE = re.compile(r"(?:[øØ⌀]|\bd\.?\s*)\s*=?\s*(\d+(?:[.,]\d+)?)", re.I)
_PHASE = re.compile(r"(?<!\d)([1-4])\s*[-–]?\s*[фf](?![а-яa-z])", re.I)
_MEASURE = re.compile(
    r"(?<![\d.])(\d+(?:\.\d+)?)\s*(мм|mm|см|мл|ml|л|кг|г|вт|w|квт|kw|шт|пар|рул|лист|мешок|°|град\.?)(?![a-zа-я])",
    re.I,
)
# Standalone metres ("2 м", "6м", "10 м х 25 мм").  Do not confuse steel
# grades like "Р4М2"/"Р6М5" or area/volume units "м2"/"м3" with length.
_METER = re.compile(
    r"(?<![a-zа-я\d.])(\d+(?:\.\d+)?)\s*м(?![a-zа-я\d])",
    re.I,
)
_TRIPLE_DIMENSION = re.compile(
    r"(?<![\d./])(\d+(?:[.,]\d+)?)\s*[×xх*]\s*(\d+(?:[.,]\d+)?)\s*[×xх*]\s*(\d+(?:[.,]\d+)?)(?![\d./])")
_PACK_MEASURE = re.compile(
    r"\(\s*\d+(?:[.,]\d+)?\s*(мл|мм|см|кг|м|г|л|шт)\b[^)]*\)", re.I)
_GRIT_NUMBER = re.compile(r"[pр](\d{1,4})")

_COLORS = {
    "бел": r"\bбел\w*",
    "черн": r"\bч[её]рн\w*",
    "сер": r"\bсер(?:ый|ая|ое|ые|ого|ой|ому|ым|ых|ую|еньк\w*)\b|\bсер\b",
    "красн": r"\bкрасн\w*",
    "син": r"\bсин(?:ий|яя|ее|ие|его|ей|им|их|юю)\b",
    "зелен": r"\bзел[её]н\w*",
    "желт": r"\bж[её]лт\w*",
    "коричнев": r"\bкоричнев\w*",
    "оранж": r"\bоранж\w*",
    "розов": r"\bрозов\w*",
    "голуб": r"\bголуб\w*",
    "фиолет": r"\bфиолет\w*",
    "бежев": r"\bбежев\w*",
    "золот": r"\bзолот\w*",
    "серебр": r"\bсеребр\w*",
    "бирюз": r"\bбирюз\w*",
    "салат": r"\bсалатов\w*",
    "хаки": r"\bхаки\b",
    "прозрач": r"\bпрозрач\w*|\bбесцвет\w*",
}
_COLOR_PATTERNS = tuple((name, re.compile(pattern)) for name, pattern in _COLORS.items())

_MATERIALS = {
    "латун": r"\bлатун\w*",
    "сталь": r"\bстальн\w*|\bстал(?:ь|и)\b|\bстальной\b",
    "чугун": r"\bчугун\w*",
    "пластик": r"\bпластик\w*|\bпластмасс\w*",
    "ппр": r"\bппр\w*|\bppr\b|\bполипропилен\w*",
    "пвх": r"\bпвх\w*|\bpvc\b",
    "пнд": r"\bпнд\w*",
    "нейлон": r"\bнейлон\w*",
    "медь": r"\bмедн\w*|\bмедь\b",
    "алюмин": r"\bалюмин\w*",
    "дерево": r"\bдерев\w*",
    "резина": r"\bрезин\w*",
    "силикон": r"\bсиликон\w*",
    "стекло": r"\bстекл\w*|\bстекольн\w*",
    "керамика": r"\bкерам\w*",
    "бетон": r"\bбетон(?:ный|ная|ное|ные|ного|ной|ному|ным|ных|ном|ную|енн\w*)?\b",
    "нержав": r"\bнержав\w*",
    "масло": r"\bмасл(?:о|яный|яная|яное|яные)\w*",
}
_MATERIAL_PATTERNS = tuple((name, re.compile(pattern)) for name, pattern in _MATERIALS.items())

_UNIT_FAMILY = {
    "кг": "масса", "г": "масса",
    "л": "объём", "мл": "объём",
    "м": "длина", "см": "длина", "мм": "длина",
    "шт": "штука", "пар": "штука", "компл": "штука", "упак": "штука", "набор": "штука",
    "рул": "рулон", "лист": "лист", "мешок": "мешок",
}


@dataclass(frozen=True)
class ProductView:
    raw: str
    canonical: str
    norm: str
    compact: str
    tokens: frozenset
    roots: frozenset
    numbers: frozenset
    number_list: tuple
    dimension: tuple
    measures: tuple
    fields: tuple
    type_id: str
    type_label: str
    purpose: str
    purpose_group: str
    brands: frozenset
    colors: frozenset
    materials: frozenset
    category: frozenset
    branch: tuple
    graph_source: str
    graph_measure_field: str
    graph_measure_value: float | None


def _root(token):
    if len(token) >= 5:
        for ending in _ENDINGS:
            if token.endswith(ending) and len(token) - len(ending) >= 3:
                return token[:-len(ending)]
    return token


def _token_matches(left_root, right_root):
    if left_root == right_root:
        return True
    if len(left_root) >= 4 and len(right_root) >= 4:
        if left_root.startswith(right_root) or right_root.startswith(left_root):
            return True
        if min(len(left_root), len(right_root)) >= 5 and fuzz.ratio(left_root, right_root) >= 88:
            return True
    return False


def _numbers(norm):
    """Extract standalone specification numbers, not digits inside model codes.

    ``60А`` and ``5 мм`` are specifications; ``Sn60Pb40``, ``SA042`` and
    ``106-002-0060`` are model/article tokens.  Counting digits embedded in
    codes made unrelated products look numerically identical (for example a
    60 A terminal block and Sn60Pb40 solder).  Fractions such as ``3/4`` are
    normalised to a decimal value; long ratios (e.g. drill length ``85/45``)
    are ignored.
    """
    values = []
    for raw in norm.split():
        token = raw.strip("()[]{}«»\"'@,.;:!?")
        if not token:
            continue
        fraction = _FRACTION.fullmatch(token)
        if fraction:
            numerator, denominator = int(fraction[1]), int(fraction[2])
            if denominator and denominator <= 20 and numerator < denominator * 4:
                values.append(f"{numerator / denominator:g}")
            continue
        diameter = _DIAMETER_NUMBER.fullmatch(token)
        if diameter:
            raw_number = diameter[1]
            try:
                value = f"{float(raw_number.replace(',', '.')):g}"
            except ValueError:
                value = raw_number
            values.append(value)
            continue
        grit = _GRIT_NUMBER.fullmatch(token)
        if grit:
            values.append(str(int(grit[1])))
            continue
        match = _NUMBER.fullmatch(token)
        if not match:
            continue
        raw_number, suffix = match.groups()
        # A mixed token with letters before/after digits is a model/article
        # code (sn60pb40, sa042, 106-002-0060), not a specification number.
        if not suffix and any(ch.isalpha() for ch in token.replace(raw_number, "", 1)):
            continue
        try:
            value = f"{float(raw_number.replace(',', '.')):g}"
        except ValueError:
            value = raw_number
        values.append(value)
    return tuple(values), frozenset(values)


def _measures(text):
    text = text.replace(",", ".")
    grouped = {}
    for raw, unit in _MEASURE.findall(text):
        try:
            value = float(raw)
        except ValueError:
            continue
        key = unit.lower().rstrip(".")
        if key in {"mm", "мм"}:
            group, value = "мм", value
        elif key == "см":
            group, value = "мм", value * 10
        elif key in {"мл", "ml"}:
            group, value = "мл", value
        elif key == "л":
            group, value = "мл", value * 1000
        elif key == "кг":
            group, value = "г", value * 1000
        elif key == "г":
            group, value = "г", value
        elif key in {"вт", "w"}:
            group, value = "Вт", value
        elif key in {"квт", "kw"}:
            group, value = "Вт", value * 1000
        elif key in {"°", "град"}:
            group, value = "°", value
        elif key in {"пар"}:
            group, value = "шт", value * 2
        else:
            group = key
        grouped.setdefault(group, []).append(value)
    for raw in _METER.findall(text):
        try:
            grouped.setdefault("мм", []).append(float(raw) * 1000)
        except ValueError:
            continue
    # Diameter notation: "Ø32", "d 5 x 85/45 мм" or "d=5".  The trailing
    # "45 мм" is the shank length, not the drill diameter, so parse both the
    # explicit diameter and the normal unit suffix (the pair comparison keeps
    # the closest/first value in the sorted group).
    for raw in _DIAMETER_MEASURE.findall(text):
        try:
            grouped.setdefault("мм", []).append(float(raw))
        except ValueError:
            continue
    # Size pairs such as "16.0 х 178 мм" or "115х280мм" list the primary
    # dimension first (drill diameter / sheet width), while the text suffix
    # only attaches millimetres to the trailing value.  Add the first pair
    # component so a query "17 мм" is compared with 16, not with the 178 mm
    # length.  The second component usually remains in the normal unit scan.
    dimension = _DIMENSION.search(text)
    if dimension:
        try:
            grouped.setdefault("мм", []).append(float(dimension[1]))
        except ValueError:
            pass
    # Three-part sizes such as pipe "50*2.2*2000" are
    # diameter * wall * length; the trailing component is the length in mm.
    # Add it to millimetres without adding the wall thickness (which would
    # corrupt closeness against the diameter/length measures).
    triple = _TRIPLE_DIMENSION.search(text)
    if triple:
        try:
            grouped.setdefault("мм", []).append(float(triple[3]))
        except ValueError:
            pass
    return tuple((key, tuple(sorted(set(values)))) for key, values in sorted(grouped.items()))


def _family_matches(text, patterns):
    return frozenset(name for name, pattern in patterns if pattern.search(text))


def _category_info(name, source_card, type_id, snapshot):
    if source_card and source_card.get("category_path"):
        path = tuple(str(part).casefold().replace("ё", "е").strip()
                     for part in source_card["category_path"][1:] if str(part).strip())
        if path:
            return frozenset(path), path[:2]
    paths = knowledge._relations(snapshot)[0]
    path = tuple(str(part).casefold().replace("ё", "е").strip()
                 for part in paths.get(type_id, ()) if str(part).strip())
    return frozenset(path), path[:2]


@lru_cache(maxsize=16384)
def product_view(name, snapshot):
    canonical = lookup_name(name or "")
    norm = normalize(canonical)
    compact = norm.replace(" ", "")
    words = tuple(word for word in norm.split()
                  if word not in _STOPWORDS and len(word) >= 2
                  and not word.replace(".", "", 1).replace(",", "", 1).isdigit())
    roots = frozenset(_root(word) for word in words)
    numbers, number_set = _numbers(norm)
    dimension = _DIMENSION.search(norm.replace(",", "."))
    dimension = ((float(dimension[1].replace(",", ".")), float(dimension[2].replace(",", ".")))
                 if dimension else ())
    measures = _measures(canonical)
    source = knowledge.source_card(canonical, snapshot) or knowledge.source_card(name, snapshot) or {}
    search = source.get("search_profile") or {}
    info = knowledge._describe(canonical, snapshot)
    tid = info[0] if info else (search.get("type_id") or "")
    label = info[1] if info else (search.get("type") or "")
    fields = {}
    for origin in (search.get("description_attributes") or {}, search.get("attributes") or {},
                   info[2] if info else {}):
        for key, value in origin.items():
            if value not in (None, ""):
                fields[key] = str(value)
    # attribute_rank adds useful labelled properties (color, coverage, power...).
    try:
        from .attribute_rank import features as rank_features
        for key, value in rank_features(canonical).items():
            if key not in fields:
                fields[key] = str(value)
    except (TypeError, ValueError):
        pass
    text_cf = canonical.casefold().replace("ё", "е")
    phase = _PHASE.search(text_cf)
    if phase and "фаза" not in fields:
        fields["фаза"] = f"{phase[1]}ф"
    entity = label or None
    _, parsed = profile(canonical, entity)
    brands = set(parsed.get("бренд", ()))
    brands.update(str(fields.get("бренд", "")).split())
    brands.discard("")
    purpose = ""
    if fields.get("назначение"):
        purpose = fields["назначение"].casefold().replace("ё", "е")
    else:
        match = re.search(r"\b(?:по|для)\s+([а-яa-z]+)", canonical.casefold().replace("ё", "е"))
        if match:
            purpose = match[0]
    purpose_group = str(search.get("purpose") or "").casefold().strip()
    if not purpose_group and tid:
        purpose_group = str(knowledge.load(snapshot).get("document_matching", {})
                            .get("type_purposes", {}).get(tid, "")).casefold().strip()
    category, branch = _category_info(canonical, source, tid, snapshot)
    return ProductView(
        raw=name or "", canonical=canonical, norm=norm, compact=compact,
        tokens=frozenset(words), roots=roots, numbers=number_set, number_list=numbers,
        dimension=dimension, measures=measures, fields=tuple(sorted(fields.items())),
        type_id=tid, type_label=label, purpose=purpose, purpose_group=purpose_group,
        brands=frozenset(brands),
        colors=_family_matches(text_cf, _COLOR_PATTERNS),
        materials=_family_matches(text_cf, _MATERIAL_PATTERNS),
        category=category, branch=branch,
        graph_source="", graph_measure_field="", graph_measure_value=None,
    )


def _graph_source(query_norm, query_raw, snapshot):
    from . import document_graph as graph
    try:
        stat = graph.FILE.stat()
        nodes = graph._load(graph.FILE, stat.st_mtime_ns, stat.st_size, snapshot)
    except (OSError, ValueError, TypeError):
        return None, None
    text = query_norm
    source = next((key for key, node in nodes.items()
                   if node["links"] and graph.matches(node, text)), None)
    if not source:
        card = knowledge.source_card(query_raw, snapshot) or {}
        profile_data = card.get("search_profile", {})
        tid = profile_data.get("type_id")
        if (nodes.get(tid, {}).get("from_card") and graph.normalized(card.get("GoodName", "")) == text
                and profile_data.get("type_source") in {"catalog_title", "reviewed_family", "name_parser"}
                and not profile_data.get("needs_type_review") and not nodes[tid]["skip"](text)):
            source = tid
    if not source:
        return None, None
    node = nodes[source]
    field = node.get("measure")
    required = graph.measure(query_norm, field) if field else None
    return nodes, (source, node, field, required)


@lru_cache(maxsize=65536)
def _graph_pair(query_norm, query_raw, target_norm, snapshot):
    nodes, source_info = _graph_source(query_norm, query_raw, snapshot)
    if not nodes or not source_info:
        return (0.0, 0.0, 0.0)
    source, node, field, required = source_info
    from . import document_graph as graph
    links = {source: 100, **node.get("links", {})}
    dest = next((key for key in links if graph.matches(nodes[key], target_norm)), None)
    if dest is None:
        return (0.0, 0.0, 0.0)
    weight = links[dest] / 100.0
    closeness = 0.0
    if required and field:
        actual = graph.measure(target_norm, field)
        if actual:
            closeness = min(required, actual) / max(required, actual)
    return (1.0, weight, closeness)


def _field_number(value):
    match = re.search(r"-?\d+(?:[.,]\d+)?", str(value))
    if not match:
        return None
    try:
        return float(match[0].replace(",", "."))
    except ValueError:
        return None


def _attrs(query, target):
    left = dict(query.fields)
    right = dict(target.fields)
    ignored = {"описание", "маркировка", "модель", "модель,", "бренд", "назначение", "цвет",
               "материал", "тип", "категория", "фасовка"}
    shared = sorted((left.keys() & right.keys()) - ignored)
    similarities, conflicts = [], 0
    for key in shared:
        a, b = left[key], right[key]
        an, bn = _field_number(a), _field_number(b)
        if an is not None and bn is not None and an > 0 and bn > 0:
            sim = min(an, bn) / max(an, bn)
            similarities.append(sim)
            if sim < 0.5:
                conflicts += 1
        else:
            a_tokens = {_root(w) for w in normalize(a).split() if len(w) >= 2}
            b_tokens = {_root(w) for w in normalize(b).split() if len(w) >= 2}
            if not a_tokens or not b_tokens:
                continue
            common = sum(1 for token in a_tokens if any(_token_matches(token, other) for other in b_tokens))
            sim = common / max(len(a_tokens), len(b_tokens))
            similarities.append(sim)
            if sim < 0.5:
                conflicts += 1
    similarity = sum(similarities) / len(similarities) if similarities else 0.0
    return similarity, (1.0 if conflicts else 0.0)


def _measure_comparison(left, right):
    left_map, right_map = dict(left), dict(right)
    shared = sorted(left_map.keys() & right_map.keys())
    closeness, conflict = [], False
    for unit in shared:
        a_values, b_values = left_map[unit], right_map[unit]
        totals = []
        for a, b in zip(a_values, b_values):
            if a <= 0 or b <= 0:
                continue
            ratio = min(a, b) / max(a, b)
            totals.append(ratio)
            if ratio < 0.65:
                conflict = True
        if totals:
            closeness.append(sum(totals) / len(totals))
    pack_conflict = False
    if "шт" in left_map and "шт" in right_map:
        a, b = left_map["шт"][0], right_map["шт"][0]
        if a > 0 and b > 0 and min(a, b) / max(a, b) < 0.75:
            pack_conflict = True
    return (sum(closeness) / len(closeness) if closeness else 0.0,
            1.0 if conflict else 0.0, 1.0 if pack_conflict else 0.0)


def _unit_hint(name):
    text = name.casefold().replace("ё", "е")
    if re.search(r"\bкг\b", text):
        return "масса"
    if re.search(r"\b(?:мл|л)\b", text):
        return "объём"
    if re.search(r"\b(?:мм|см|м)\b", text):
        return "длина"
    if re.search(r"\bшт\b", text):
        return "штука"
    return ""


def _unit_comparison(query_raw, unit, candidate_raw=""):
    hint = _unit_hint(query_raw)
    if not hint:
        return 0.0, 0.0
    card_unit = (unit or "").casefold().strip().rstrip(".")
    if not card_unit:
        return 0.0, 0.0
    family = _UNIT_FAMILY.get(card_unit, "")
    if not family:
        return 0.0, 0.0
    if family == hint:
        return 1.0, 0.0
    # A piece/package card often carries its length/volume in parentheses,
    # e.g. "Труба ... Jakko (200 м)" with catalog unit "шт".  That packaging
    # measure is compatible with the query's length/volume/weight hint rather
    # than a unit conflict.
    if candidate_raw:
        pack_families = {
            _UNIT_FAMILY.get(found.casefold(), "")
            for found in _PACK_MEASURE.findall(candidate_raw.casefold().replace("ё", "е"))
        }
        if hint in pack_families:
            return 1.0, 0.0
    # A package/roll/sheet can legitimately hold weight/length/volume; only
    # report a conflict for standard incompatible measurement families.
    if card_unit in {"кг", "г", "л", "мл", "м", "см", "мм", "шт", "набор"}:
        return 0.0, 1.0
    return 0.0, 0.0


def _price_closeness(receipt_price, accounting_price):
    if receipt_price in (None, "") or accounting_price in (None, ""):
        return 0.0
    try:
        left = Decimal(str(receipt_price).replace(",", "."))
        right = Decimal(str(accounting_price).replace(",", "."))
    except (InvalidOperation, ValueError, TypeError):
        return 0.0
    if not left.is_finite() or not right.is_finite() or left <= 0 or right <= 0:
        return 0.0
    ratio = min(left, right) / max(left, right)
    return float(ratio)


def _type_relation(query, target, snapshot):
    if not query.type_id or not target.type_id:
        return 0.0, 0.0, 0.0
    if query.type_id == target.type_id:
        return 1.0, 1.0, 0.0
    paths, relatives, _ = knowledge._relations(snapshot)
    left, right = query.type_id, target.type_id
    path, target_path = paths.get(left), paths.get(right)
    same_branch = bool(path and target_path and path[:2] == target_path[:2])
    same_leaf = same_branch and path == target_path
    if {left, right} == {"T0109", "T0274"}:
        proximity = 0.5
    elif right in relatives.get(left, ()):
        proximity = 0.38
    elif same_leaf:
        proximity = 0.8
    elif same_branch:
        proximity = 0.22
    else:
        proximity = 0.0
    related = 1.0 if proximity and left != right else 0.0
    return proximity, related, 1.0 if same_branch else 0.0


def _text_purpose_match(query, target):
    if not query.purpose or not target.purpose:
        return 0.0
    if query.purpose == target.purpose:
        return 1.0
    # Short "по ..." purposes use the same root (дереву/дерево); ignore the
    # preposition itself, otherwise any two "для ..." purposes would match.
    stop = {"для", "под", "при", "или", "без"}
    left = {_root(word) for word in query.purpose.split() if len(word) >= 4 and word not in stop}
    right = {_root(word) for word in target.purpose.split() if len(word) >= 4 and word not in stop}
    return 1.0 if left and right and left & right else 0.0


def _graph_features(query_view, target_view, snapshot):
    return _graph_pair(query_view.norm, query_view.raw, target_view.norm, snapshot)


def pair_features(query, candidate, snapshot, *, receipt_price=None, accounting_price=None,
                  unit=None, query_view=None, target_view=None):
    """Return an ordered list of feature values in ``FEATURES`` order."""
    q = query_view or product_view(query, snapshot)
    t = target_view or product_view(candidate, snapshot)
    canonical_query = q.canonical
    canonical_target = t.canonical

    type_proximity, related_type, same_branch = _type_relation(q, t, snapshot)
    same_type = 1.0 if q.type_id and q.type_id == t.type_id else 0.0
    purpose_group_match = 1.0 if (q.purpose_group and q.purpose_group == t.purpose_group) else 0.0
    graph_link, graph_weight, graph_size = _graph_features(q, t, snapshot)
    type_conflict = 1.0 if (
        q.type_id and t.type_id and q.type_id != t.type_id
        and type_proximity == 0 and not graph_link and not same_branch
        and not purpose_group_match
    ) else 0.0

    matched = 0
    matched_roots = set()
    for root in q.roots:
        if any(_token_matches(root, other) for other in t.roots):
            matched += 1
            matched_roots.add(root)
    token_containment = matched / len(q.roots) if q.roots else 0.0
    union = q.roots | t.roots
    token_jaccard = len(matched_roots) / len(union) if union else 0.0

    char_similarity = fuzz.token_set_ratio(q.norm, t.norm) / 100.0 if q.norm and t.norm else 0.0
    char_partial = fuzz.partial_ratio(q.norm, t.norm) / 100.0 if q.norm and t.norm else 0.0
    char_wratio = fuzz.WRatio(q.norm, t.norm) / 100.0 if q.norm and t.norm else 0.0
    left_grams = {q.compact[i:i + 3] for i in range(max(0, len(q.compact) - 2))}
    right_grams = {t.compact[i:i + 3] for i in range(max(0, len(t.compact) - 2))}
    char_ngram = (len(left_grams & right_grams) / len(left_grams | right_grams)
                  if left_grams and right_grams else 0.0)
    exact = 1.0 if q.norm and q.norm == t.norm else 0.0

    model_tokens = [
        word for word in q.norm.split()
        if len(word) >= 3 and any(ch.isdigit() for ch in word)
        and any(ch.isalpha() for ch in word)
    ]
    model_overlap = (sum(1 for word in model_tokens if word in t.compact)
                     / len(model_tokens) if model_tokens else 0.0)

    num_common = len(q.numbers & t.numbers)
    numbers_containment = num_common / len(q.numbers) if q.numbers else 0.0
    numbers_union = q.numbers | t.numbers
    numbers_jaccard = num_common / len(numbers_union) if numbers_union else 0.0

    dimension_closeness = 0.0
    if q.dimension and t.dimension:
        ratios = [min(a, b) / max(a, b) if a > 0 and b > 0 else 0.0
                  for a, b in zip(q.dimension, t.dimension)]
        dimension_closeness = sum(ratios) / len(ratios)

    measure_closeness, measure_conflict, pack_conflict = _measure_comparison(q.measures, t.measures)
    attr_similarity, attr_conflict = _attrs(q, t)
    purpose_match = _text_purpose_match(q, t)

    brand_match = 1.0 if q.brands and t.brands and q.brands & t.brands else 0.0
    brand_conflict = 1.0 if q.brands and t.brands and not (q.brands & t.brands) else 0.0
    color_match = 1.0 if q.colors and t.colors and q.colors & t.colors else 0.0
    color_conflict = 1.0 if q.colors and t.colors and not (q.colors & t.colors) else 0.0
    material_match = 1.0 if q.materials and t.materials and q.materials & t.materials else 0.0
    material_conflict = 1.0 if q.materials and t.materials and not (q.materials & t.materials) else 0.0
    category_union = q.category | t.category
    category_overlap = len(q.category & t.category) / len(category_union) if category_union else 0.0

    weights = knowledge._relations(snapshot)[2]
    parts = {
        "type": type_proximity,
        "name": token_containment,
        "purpose": purpose_match if q.purpose and t.purpose else None,
        "attributes": attr_similarity if (q.fields and t.fields and attr_similarity > 0) else None,
        "category": (1.0 if same_type or (q.branch and q.branch == t.branch)
                     else 0.7 if same_branch else 0.0),
        "brand": brand_match if q.brands and t.brands else None,
    }
    active = {key: value for key, value in parts.items() if value is not None}
    heuristic = (sum(weights.get(key, 0) * value for key, value in active.items()) /
                 max(1, sum(weights.get(key, 0) for key in active)))

    unit_match, unit_conflict = _unit_comparison(q.raw, unit, t.raw)
    price_closeness = _price_closeness(receipt_price, accounting_price)

    values = (
        same_type, related_type, type_proximity, type_conflict, same_branch,
        purpose_group_match, token_containment, token_jaccard, char_similarity,
        char_partial, char_wratio, char_ngram, exact, model_overlap,
        numbers_containment, numbers_jaccard, dimension_closeness, measure_closeness,
        measure_conflict, pack_conflict, attr_similarity, attr_conflict, purpose_match,
        brand_match, brand_conflict, color_match, color_conflict, material_match,
        material_conflict, category_overlap, graph_link, graph_weight, graph_size,
        heuristic, unit_match, unit_conflict, price_closeness,
    )
    assert len(values) == len(FEATURES)
    return [max(0.0, min(1.0, float(value))) for value in values]


def feature_dict(values):
    return dict(zip(FEATURES, values, strict=True))


def feature_value_text(feature, value):
    hint = FEATURE_HINTS.get(feature, "{value:.0%}")
    try:
        return hint.format(value=float(value))
    except (ValueError, KeyError):
        return f"{float(value):.2f}"
