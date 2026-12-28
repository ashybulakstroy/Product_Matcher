"""Interpret product words for lookup without rewriting receipt evidence."""
import re
from functools import lru_cache

# Replace only complete product words. Never transliterate model numbers or brands.
_WORDS = ("кабель ввг нг болгарка конвектор маркер розетка грунтовка батарейка "
          "адаптер отвод американка тройник кран папа мама").split()
_VISUAL = str.maketrans("авегзиклмнопрстухьбд", "aber3uknmhonpctyxb6a")
_ALIASES = {word.translate(_VISUAL): word for word in _WORDS}
_ALIASES.update({"eonrapka":"болгарка", "agantep":"адаптер", "amepnkahka":"американка",
                 "tpohk":"тройник", "pyhtobka":"грунтовка", "eatapek":"батарейка",
                 "кабөль":"кабель", "бокорез":"бокорезы"})


def is_service_name(name):
    return bool(re.match(r"^(?:доставка\b|резка\s+\d+$)", name.strip(), re.I))


def _word(match):
    raw = match[0]
    key = raw.casefold()
    if key in _WORDS:
        return raw
    return _ALIASES.get(key, _ALIASES.get(key.translate(_VISUAL), raw))


@lru_cache(maxsize=8192)
def lookup_name(name):
    text = re.sub(r"\b[\w]+\b", _word, name)
    for pattern, replacement in (
        (r"^ko(?= ltm\s+ø\d+/\d+)", "Кольцо"),
        (r"^pt zima ab(?= б/з)", "Розетка ZIMA двойная"),
        (r"^б[рp]r(?= врезка)", "PPR"),
        (r"^yhuta3?\s+komnakt\b", "Унитаз компакт"),
        (r"^девржнои нождака$", "Держак для наждачной бумаги"),
        (r"\$eh технический\b", "Фен технический"),
        (r"трековый свет-\s*-huk\b", "Трековый светильник"),
        (r"^башмак (ø\d+) \(цветой\)", r"Башмак \1 (цветной)"),
        (r"^полко держател\b", "Полкодержатель"),
        (r"ржав-\s+чине", "ржавчине"),
        (r"расц-\s+вет\b", "Расцвет"),
    ):
        text = re.sub(pattern, replacement, text, flags=re.I)
    text = re.sub(r"\bслив\s+раздвижной\s+для\s+нитаза\b", "слив раздвижной для унитаза", text, flags=re.I)
    text = re.sub(r"\bсиликон\b(?=\s+(?:универсальн|санитарн|белый))", "силиконовый герметик", text, flags=re.I)
    text = re.sub(r"\b(отвод|клипсы)\s+0(\d{2})\b", r"\1 Ø\2", text, flags=re.I)
    text = re.sub(r"\b(?:epmamеht|epmameht)\s+ный\b", "перманентный", text, flags=re.I)
    return text


# A shared noun or category can describe a component or a different use.
_CONTEXT = [
    (r"\bсиликоновый герметик\b", r"\bгерметик\b.*силикон|силикон\w*\s+герметик\b"),
    (r"^ящик\s+1[фf]\b", r"щит\b.*модул|бокс\b.*модул|ящик.*(?:электр|сч[её]тчик)"),
    (r"^насадка для нарез(?:ки|ания) резьбы", r"клупп|резьбонарез"),
    (r"^черенок\b", r"^черенок\b"),
    (r"^тряпка\b", r"тряпк|ветошь|микрофибр"),
    (r"^микроволновая печь\b", r"микроволн|свч\b"),
    (r"^пакет\w* для мусора\b", r"(?:меш|пакет).*мусор"),
    (r"^уголок\s+\d+\s+т\.", r"уголок\s+\d+\s*[xх*×]"),
]


@lru_cache(maxsize=8192)
def context_pattern(name):
    for source, target in _CONTEXT:
        if re.search(source, name.strip(), re.I):
            return re.compile(target, re.I)


def contextual_options(query, cards, pattern):
    from rapidfuzz import fuzz
    fraction = re.search(r'\b\d+/\d+\b', query)
    found = []
    for card in cards:
        name = card["name"]
        if card.get("service") or not pattern.search(name):
            continue
        score = fuzz.WRatio(query.casefold(), name.casefold())
        if re.fullmatch(r"черенок", name.strip(), re.I):
            score = 95
        if "силиконовый герметик" in query.casefold():
            volumes = re.findall(r"\d{2,3}", query.replace("О", "0"))
            if any(re.search(rf"\b{n}\s*(мл|ml)\b", name, re.I) for n in volumes):
                score += 25
        if fraction and fraction[0] in name:
            score += 15
        found.append(dict(card, score=round(min(100, score), 1), requires_review=True,
                          match_method="functional_analog", origin="name_fallback",
                          reasons=["Документальный аналог по назначению"]))
    return sorted(found, key=lambda x: -x["score"])
