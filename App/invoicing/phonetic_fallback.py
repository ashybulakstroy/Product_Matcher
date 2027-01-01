"""Last-resort documentary suggestions from a local 1C stock snapshot."""
from collections import defaultdict
from hashlib import sha256
import json
import logging
import math
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from threading import Lock

from rapidfuzz.distance import Levenshtein

from .automatic_identity import conflicting_use
from .catalog_1c import sufficient_stock
from App.matching.ranking import _price
from .product_terms import is_service_name, context_pattern


CACHE = Path(__file__).resolve().parents[2] / "data" / ".cache" / "stock_terms"
_lock = Lock()
_latin = str.maketrans("АВЕКМНОРСТХУ", "ABEKMHOPCTXY")
_groups = str.maketrans({ch: str(i) for i, group in enumerate(
    ("аеёиоуыэюяьъй", "бпфв", "гкх", "дт", "жшщч", "зсц", "л", "мн", "р"))
    for ch in group})


def _head(name):
    # A fitting "for a radiator" is not evidence of a radiator match.
    return re.split(r"\b(?:для|под|без|с|со|от)\b",name,maxsplit=1,flags=re.I)[0]


def _terms(name):
    for token in re.findall(r"\b[а-яёa-z]{3,}\b", name, re.I):
        if re.search("[a-z]", token, re.I):
            token = token.upper().translate(_latin)
        yield token.lower().replace("ё", "е")


def _sound(word):
    # Russian Soundex variant. Keep the initial and all consonant groups.
    tail = re.sub(r"(\d)\1+", r"\1", word[1:].translate(_groups))
    return word[0] + tail.replace("0", "")


def _primary_terms(name):
    return set(_terms(re.sub(r"\([^()]*\)", " ", _head(name))))


def _variants(word, data):
    """Look up inflections, transpositions and near sounds in existing stock."""
    yield word, 1.
    if len(word)<5:
        return
    postings = data["postings"]
    seen = {word}
    # Require a shared base, allowing only common noun endings.
    endings = ("","а","я","и","ы","у","ю","е","ов","ей","ом","ами","ях","ах")
    for ending in endings:
        if not word.endswith(ending):
            continue
        stem = word.removesuffix(ending)
        if len(stem)<5:
            continue
        for suffix in endings:
            other = stem+suffix
            if other in postings and other not in seen:
                seen.add(other)
                yield other,.9
    if 7<=len(word)<=48:
        for pos in range(2,len(word)-1):
            other = word[:pos]+word[pos:pos+2][::-1]+word[pos+2:]
            if other in postings and other not in seen:
                seen.add(other)
                yield other,.8
    for other in data["sounds"].get(_sound(word),()):
        limit = 2 if min(len(word),len(other))>=9 else 1
        distance = Levenshtein.distance(word,other,score_cutoff=limit)
        if other not in seen and distance<=limit:
            yield other,.65 if distance==1 else .5


def _build(cards):
    postings, sounds = defaultdict(list), defaultdict(list)
    for i, card in enumerate(cards):
        if not card.get("service"):
            for word in sorted(set(_terms(card["name"]))):
                postings[word].append(i)
    for word in postings:
        if re.fullmatch("[а-я]{5,}", word):
            sounds[_sound(word)].append(word)
    return dict(postings=dict(postings), sounds=dict(sounds))


def attach(index):
    """One file per database. Snapshot IDs change only on stock publication."""
    key = sha256(index["database_id"].encode()).hexdigest()[:24]
    path = CACHE / (key + ".json")
    snapshot = index["snapshot_id"]
    with _lock:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if (isinstance(data, dict) and data.get("snapshot")==snapshot
                    and all(isinstance(data.get(k),dict) for k in ("postings","sounds"))):
                index["stock_terms"] = data
                return
        except (OSError, ValueError):
            pass
        data = dict(_build(index["items"]), snapshot=snapshot)
        index["stock_terms"] = data
        temp = None
        try:
            CACHE.mkdir(parents=True,exist_ok=True)
            with NamedTemporaryFile("w", dir=CACHE, encoding="utf-8", delete=False) as f:
                temp = Path(f.name)
                json.dump(data,f,ensure_ascii=False,separators=(",",":"))
            temp.replace(path)
        except OSError:
            logging.warning("Stock term cache unavailable, using memory",exc_info=True)
        finally:
            if temp and temp.exists():
                temp.unlink(missing_ok=True)


def search(source, index, quantity, eligible, *, limit=10):
    query = source["name"]
    data = index.get("stock_terms")
    if not data or is_service_name(query):
        return []
    cards, postings = index["items"], data["postings"]
    scores = defaultdict(float)
    evidence = defaultdict(dict)
    for word in sorted(_primary_terms(query)):
        # Brand and adjective matches support a noun but cannot qualify alone.
        anchor = (bool(re.fullmatch("[а-я]{4,}",word))
                  and not word.endswith(("ый","ий","ая","ое","ые","ого","ский","яя","ее","ую"))
                  and word not in {"набор","комплект","упаковка","цвет","штук"})
        variants = list(_variants(word,data)) if anchor else [(word,1.)]
        family = {i for term,_ in variants for i in postings.get(term,())}
        idf = math.log((1+len(cards))/(1+len(family)))
        seen = set()
        for other,weight in variants:
            hits = postings.get(other,())
            for i in hits:
                if i in seen or i>=len(cards) or other not in _primary_terms(cards[i]["name"]):
                    continue
                seen.add(i)
                scores[i] += weight*idf
                if anchor and idf>=2:
                    evidence[i][other] = word if word==other else f"{word} → {other}"
    pattern = context_pattern(query)
    price = _price(source.get("price"))
    purpose = set(_terms(query[len(_head(query)):])) - {"для","под","без"}
    results = []
    for i, matches in evidence.items():
        card = cards[i]
        name = card["name"]
        hits = list(matches.values())
        if (not card.get("unit") or card.get("service") or is_service_name(name)
                or not sufficient_stock(card,quantity) or not eligible(card)
                or (pattern and not pattern.search(name)) or conflicting_use(query,name)):
            continue
        unit = source.get("unit")
        if unit and unit.casefold().strip(". ")!=card["unit"].casefold().strip(". "):
            continue
        reasons = ["Резервный поиск по остаткам", "Сходство слов — "+", ".join(hits)]
        common = purpose.intersection(_terms(name))
        if common:
            reasons.append("Общие признаки назначения — "+", ".join(sorted(common)))
        score = round(scores[i] + len(common),3)
        cost = _price(card.get("accounting_price"))
        distance = None
        if price and cost:
            distance = abs(price-cost)
            if max(price,cost)>=2*min(price,cost):
                reasons.append("Большое отклонение цены — проверьте назначение и единицу")
        result = dict(card,score=score,match_method="phonetic_fallback",
                      requires_review=True,reasons=reasons)
        results.append(((-score,distance is None,distance,card["id"]),result))
    results.sort(key=lambda pair:pair[0])
    # Assignment uses numeric weights. Keep the price tie-break strictly
    # smaller than one 0.001 step of the primary relevance score.
    ranked = []
    previous = None
    for key, result in results[:limit]:
        if previous is None or key[0]!=previous[0]:
            rank = 0
        elif key[1:3]!=previous[1:3]:
            rank += 1
        result["allocation_score"] = result["score"] - rank * (.0005/limit)
        previous = key
        ranked.append(result)
    return ranked


def allocate(pools):
    """Maximize the number of occupied rows, then their total relevance."""
    from .invoice_assignment import maximum_assignment
    bonus = 1 + sum(max((p["allocation_score"] for p in pool),default=0)
                    for pool in pools)
    weighted = [[dict(p, allocation_score=bonus+p["allocation_score"]) for p in pool]
                for pool in pools]
    return maximum_assignment(weighted)
