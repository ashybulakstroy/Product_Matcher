"""Review-only retrieval from live 1C stock when product knowledge is absent."""
from functools import lru_cache
import logging
import os
from pathlib import Path
import re

from rapidfuzz import fuzz, process

from App.matching.algorithms.lexical import bm25_14, tfidf_15
from .attribute_rank import adjustment
from .automatic_identity import conflicting_use
from .catalog_1c import sufficient_stock
from .name_fallback import entity_of, normalize, profile
from .product_terms import context_pattern, is_service_name, lookup_name


@lru_cache(maxsize=32768)
def _text(name):
    text = normalize(name)
    text = re.sub(r"\bпресс?\s*шайб", "прессшайб", text)
    if text.startswith("прессшайб"):
        text = "саморез " + text
    if re.search(r"\b(?:утюг|паяльник|аппарат)\b.*\bтруб", text):
        text = re.sub(r"^(?:утюг|паяльник)(?: для (?:пайки|сварки))?(?: для)? ", "аппарат для сварки ", text)
    entity = entity_of(text)
    return f"{entity} {text}" if entity and entity not in text else text


@lru_cache(maxsize=2)
def _vectors(names):
    from App.matching.algorithms.semantic.e5 import prepare_catalog
    return prepare_catalog([{"name": name} for name in names])[0]


@lru_cache(maxsize=512)
def _encode(text):
    from App.matching.algorithms.semantic.e5 import get_encoder
    return get_encoder().encode([text], "query: ")[0]


def warmup(names):
    """Build local search indices before the first invoice request."""
    normalized = tuple(map(_text, names))
    bm25_14._prepare(normalized)
    tfidf_15._prepare(normalized)
    _semantic(names, normalized[0])


def _semantic(names, text):
    from App.matching.algorithms.semantic.model import MODEL_DIR, FILES
    if not all((MODEL_DIR / part).is_file() for part in FILES):
        return {}
    try:
        similarities = _vectors(names) @ _encode(text)
        return {i: float(value) for i, value in enumerate(similarities)}
    except Exception:
        logging.exception("Local E5 unavailable, continuing with lexical stock search")
        return {}


_neighbors = ()


def set_neighbors(entries):
    """Reuse the already loaded Torgsoft snapshot without reopening Excel."""
    global _neighbors
    _neighbors = tuple(entry["name"].casefold() for entry in entries if entry.get("name"))


def _nearby(query, entity, index, *, expand=False):
    scores = {}
    if _neighbors and (entity or expand):
        source = _words(query.casefold())
        for name, _, _ in process.extract(query.casefold(), _neighbors, scorer=fuzz.ratio,
                                          score_cutoff=78, limit=4):
            if name == query.casefold():
                continue
            other = entity_of(normalize(name))
            if entity and other != entity and (other or not expand):
                continue
            if not (entity and entity == other) and not source.intersection(_words(name)):
                continue
            for i, score in tfidf_15._scores(_text(name), index).items():
                scores[i] = max(scores.get(i, 0), score)
    return scores


def _words(text):
    return {w[:5] for w in re.findall(r"[а-яa-z]{3,}", text)
            if w not in {"для", "под", "без", "белый", "черный", "серый", "набор"}}


def _short_query(text):
    """Keep the original for dimension checks, suppress model numbers in a second view."""
    words = re.findall(r"\b[а-я]{3,}\b", text)
    return " ".join(w for w in words if w not in {"компл", "коробка", "без"})[:96]


@lru_cache(maxsize=1)
def _cross_model():
    import hashlib
    root = Path(__file__).resolve().parents[2] / ".cache/hybrid/cross"
    files = {"model_quint8_avx2.onnx": "6c2513767fb63d008a4377bef7a7a3555433d9436342bb53e35a3a72ffc52d4b",
             "tokenizer.json": "62c24cdc13d4c9952d63718d6c9fa4c287974249e16b7ade6d5a85e7bbb75626"}
    for name, digest in files.items():
        if not (root / name).is_file():
            return None
        with (root / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                return None
    import onnxruntime as ort
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(root / "tokenizer.json"))
    tok.enable_truncation(max_length=128)
    tok.enable_padding(pad_id=1, pad_token="<pad>")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    session = ort.InferenceSession(str(root / "model_quint8_avx2.onnx"), opts,
                                   providers=["CPUExecutionProvider"])
    return tok, session


@lru_cache(maxsize=512)
def _cross_scores(query, names):
    """Optional local mMARCO mMiniLMv2-L12-H384-v1, only for admitted pairs."""
    import numpy as np
    model = _cross_model()
    if not model:
        return ()
    tok, session = model
    batch = tok.encode_batch([(query, name) for name in names])
    logits = session.run(None, {
        "input_ids": np.asarray([b.ids for b in batch], dtype=np.int64),
        "attention_mask": np.asarray([b.attention_mask for b in batch], dtype=np.int64),
    })[0].reshape(-1)
    return tuple(map(float, logits)) if np.isfinite(logits).all() else ()


def _rerank(text, results):
    if len(results) < 2 or os.getenv("INVOICE_HYBRID_CROSS", "1") == "0":
        return
    shortlist = results[:10]
    try:
        logits = _cross_scores(_short_query(text) or text, tuple(c["name"] for c in shortlist))
    except Exception:
        logging.exception("Cross-encoder unavailable, preserving hybrid order")
        return
    if not logits:
        return
    # Relative evidence only. Do not turn a logit into a match probability.
    best = max(logits)
    for card, logit in zip(shortlist, logits):
        bonus = max(0., 3 + logit - best)
        card["score"] = min(99, round(card["score"] + bonus, 2))
        card["reasons"].append(f"Cross-Encoder · поправка +{bonus:.1f} балла")


def search(query, index, existing, eligible, required_quantity):
    query = lookup_name(query)
    cards = index.get("items") or []
    if not cards or is_service_name(query):
        return []
    text = _text(query)
    words = _words(text)
    if not words:
        return []
    pattern = context_pattern(query)
    anchor = next(iter(re.findall(r"[а-яa-z]{3,}", text)), "")[:5]
    pipe_tool = text.startswith("аппарат для сварки") and "труб" in text
    names = tuple(c.get("name") or "" for c in cards)
    normalized = tuple(map(_text, names))
    entity, attrs = profile(query)
    sparse = tfidf_15._prepare(normalized)
    tf = tfidf_15._scores(text, sparse)
    bm = bm25_14._scores(text, bm25_14._prepare(normalized))
    semantic = _semantic(names, text)
    trusted = {c["id"]: c for c in existing if c.get("id")}

    def available(c):
        if c.get("id") in (None, "") or c.get("service") or not c.get("unit") or not c.get("name"):
            return False
        if required_quantity is None:
            if not sufficient_stock(c, c.get("stock_quantity")):
                return False
        elif not sufficient_stock(c, required_quantity):
            return False
        return not eligible or eligible(c)

    allowed = {}
    # Preserve the original ranking whenever it already found usable options.
    for expand in (False, True):
        short = _short_query(text) if expand else ""
        shortened = _semantic(names, short) if short and short != text else {}
        neighbors = _nearby(query, entity, sparse, expand=expand)
        # Fuse ranks only after checking live eligibility. Never cache stock or reservations.
        ranks = {}
        for label, scores in (("BM25", bm), ("TF-IDF", tf), ("E5", semantic),
                              ("E5 кратко", shortened), ("Торгсофт", neighbors)):
            count = 0
            for i in sorted(scores, key=scores.get, reverse=True):
                if i not in allowed:
                    allowed[i] = available(cards[i])
                if not allowed[i]:
                    continue
                count += 1
                ranks.setdefault(i, {})[label] = count
                if count == 40:
                    break
        for i, card in enumerate(cards):
            if card.get("id") in trusted and available(card):
                ranks.setdefault(i, {})["Контекст"] = 1

        results = []
        for i, positions in ranks.items():
            card, name = cards[i], names[i]
            if is_service_name(name) or conflicting_use(query, name) or (pattern and not pattern.search(name)):
                continue
            target = normalized[i]
            if pipe_tool and "труб" not in target:
                continue
            if "прессшайб" in text and "прессшайб" not in target:
                continue
            other, fields = profile(target)
            same = bool(entity and entity == other)
            shared = words & _words(target)
            # RRF alone always has a winner, even for an absent product.
            lexical = tf.get(i, 0)
            semantic_rank = min(positions.get("E5", 41), positions.get("E5 кратко", 41))
            semantic_support = (expand and semantic_rank <= 5 and anchor in shared
                                and positions.get("TF-IDF", 41) <= 40
                                and (not other or not entity or same))
            if not same and card["id"] not in trusted:
                if not shared or (anchor not in shared and len(shared) < 2):
                    continue
                if not semantic_support and lexical < .18 and not (semantic.get(i, 0) >= .84 and lexical >= .10):
                    continue
            head, _, purpose = normalize(name).partition(" для ")
            if anchor in _words(purpose) and anchor not in _words(head):
                continue
            points, differences = adjustment(query, name)
            material = attrs.get("материал", set())
            matched = material & fields.get("материал", set())
            level = 1 if same and (not material or matched) else 2 if same else 3
            # Both E5 views supply one vote, even if the same product ranks twice.
            votes = dict(positions)
            if "E5 кратко" in votes:
                votes["E5"] = min(votes.get("E5", 41), votes.pop("E5 кратко"))
            fusion = sum(61 / (60 + pos) for pos in votes.values())
            score = 12 * fusion + 35 * lexical + 12 * same + max(-15, min(points, 15))
            reasons = ["Поиск по остаткам 1С без базы знаний", "Методы поиска — " + ", ".join(positions)]
            if same:
                reasons.append("Общий вид товара — " + entity)
            elif semantic_support:
                reasons.append("Высокая позиция E5 и общее ключевое слово. Проверьте исполнение и материал.")
            if material and not matched:
                reasons.append("Совпадение материала не подтверждено")
            if card["unit"].casefold().startswith("уп"):
                reasons.append("Упаковка 1С — проверьте количество и коэффициент пересчёта")
            reasons.extend(differences)
            results.append(dict(card, score=round(min(99, max(1, score)), 2),
                                search_level=level, match_method="functional_analog",
                                origin="name_fallback", requires_review=True, reasons=reasons))
        if results:
            break

    def order(c):
        return c["search_level"], -c["score"], c["name"]
    results.sort(key=order)
    if expand:
        _rerank(text, results)
        results.sort(key=order)
    from .analog_ranker import enough_options
    for level in (1, 2):
        narrow = [c for c in results if c["search_level"] <= level]
        if enough_options(narrow):
            return narrow[:10]
    return results[:10]


# Offline audit only. A purpose is a retrieval hint, never proof of identity.
FUNCTIONS = {
    "перекрытие потока": r"\b(?:кран(?:ы|а)?|вентиль|вентили|задвижка трубопроводная)\b",
    "монтаж и ремонт радиатора": r"(?:рем)?комплект\w*\s+(?:для\s+)?радиатор|радиаторн\w*\s+(?:рем)?комплект",
    "герметизация резьбы": r"фум\s*[- ]?\s*лент|лент\w* фум|л[её]н сантех|паст\w*.*\bл[её]н\b|уплотн\w* резьб|нить сантех",
    "сброс давления или воздуха": r"сбросник|воздухоотвод|маевск|клапан (?:сброса|предохранит)",
    "соединение труб": r"\b(?:муфта|фитинг|тройник|полуотвод|отвод|полусгон|американка)\b",
    "отопление помещений": r"^радиатор(?:ы)?\b|конвектор|обогреватель",
    "водоочистка": r"фильтр.*вод|водоочист",
    "крепление деталей": r"\b(?:саморез|шуруп|гвоздь|дюбель|анкер)",
    "сверление": r"\b(?:дрель|перфоратор|сверло)",
    "электропроводка": r"\b(?:провод|кабель|розетка|выключатель)\b",
    "окраска": r"\b(?:эмаль|краска|грунтовка|кисть|валик)\b",
    "освещение": r"\b(?:лампа|светильник|люстра|прожектор)\b",
}
_TOPICS = {
    "Сантехника и отопление": r"ппр|\bppr\b|труб|муфт|кран\b|отвод|радиатор|тройник|водопров|сантех",
    "Электрика": r"кабел|ламп|розет|выключат|светильник|провод",
    "Отделка": r"грунтовк|эмал|краск|штукатур|шпакл|обои",
    "Крепёж": r"анкер|саморез|шуруп|дюбель|гвозд",
}


def receipt_topic(rows):
    names = [normalize(r["source_name"]) for r in rows]
    counts = sorted(((sum(bool(re.search(pattern, n)) for n in names), topic)
                     for topic, pattern in _TOPICS.items()), reverse=True)
    count, topic = counts[0]
    return topic if count >= max(2, len(rows)*.4) and count > counts[1][0] else "Смешанный"


def audit_rows(rows, cards, labels, infer=None):
    """Trace only open lines. Keep occupied and insufficient matches as evidence."""
    from collections import defaultdict
    from decimal import Decimal
    from .invoice_identity import product_keys
    topic = receipt_topic(rows)
    owners = {k: r["row_id"] for r in rows if r.get("name") for k in product_keys(r)}
    names = [normalize(c["name"]) for c in cards]
    output = []
    for n, row in enumerate(rows):
        if row.get("name"):
            continue
        query = row["source_name"]
        text = normalize(query)
        purposes = [label for label, pattern in FUNCTIONS.items() if re.search(pattern, text)]
        unit = row.get("source_unit") or row.get("unit")
        hypothesis = infer(query, topic) if infer else None
        groups = {method: int(v[len(cards)+n]) for method, v in labels.items()}
        evidence = []
        for i, (card, target) in enumerate(zip(cards, names)):
            if card.get("service") or is_service_name(target) or conflicting_use(query, target):
                continue
            matches = [p for p in purposes if re.search(FUNCTIONS[p], target)]
            predicted = bool(hypothesis in FUNCTIONS and re.search(FUNCTIONS[hypothesis], target))
            cluster = [k for k, g in groups.items() if g >= 0 and labels[k][i] == g]
            if not (matches or predicted or len(cluster) >= 2):
                continue
            owner = next((owners[k] for k in sorted(product_keys(card)) if k in owners), None)
            reasons = []
            if not matches:
                reasons.append("назначение не подтверждено")
            if owner is not None:
                reasons.append(f"занято строкой {owner}")
            if not card.get("unit") or (unit and unit != card["unit"]):
                reasons.append("проверить единицу измерения")
            if not sufficient_stock(card, row["quantity"]):
                reasons.append("недостаточно остатка" if card.get("stock_quantity") is not None else "остаток неизвестен")
            if re.search(r"\bгаз\w*", text) and not re.search(r"\bгаз\w*", target):
                reasons.append("назначение для газа не подтверждено")
            context = bool(topic in _TOPICS and re.search(_TOPICS[topic], target))
            evidence.append(dict(name=card["name"], id=card["id"], unit=card.get("unit"),
                                 stock=str(card.get("stock_quantity")), reasons=reasons,
                                 groups=matches, llm=predicted, clusters=cluster, context=context,
                                 requires_review=True))
        evidence.sort(key=lambda c: (not c["groups"], bool(c["reasons"]), not c["context"],
                                     not c["llm"], -len(c["clusters"]), c["name"]))
        partial = defaultdict(dict)
        for c in evidence:
            if c["reasons"] == ["недостаточно остатка"] and sufficient_stock(
                    {"stock_quantity": c["stock"]}, c["stock"]):
                partial[c["name"].casefold().strip(), c["unit"]][c["id"]] = Decimal(c["stock"])
        possible = [dict(name=name, unit=u, parts=list(map(str, amounts.values())),
                         ids=list(amounts), total=str(sum(amounts.values())))
                    for (name, u), amounts in partial.items()
                    if len(amounts)>1 and sum(amounts.values()) >= Decimal(str(row["quantity"]))]
        output.append(dict(row=row["row_id"], query=query, quantity=str(row["quantity"]),
                           check_combined_stock=possible,
                           purpose=purposes, model_hypothesis=hypothesis,
                           cluster_sizes={k: int(sum(v[:len(cards)] == groups[k])) if groups[k]>=0 else 0
                                          for k,v in labels.items()},
                           candidates=evidence[:15],
                           status="проверить" if any(not c["reasons"] for c in evidence)
                           else "нет допустимых кандидатов"))
    return dict(topic=topic, total=len(rows), filled=len(rows)-len(output), diagnostics=output)
