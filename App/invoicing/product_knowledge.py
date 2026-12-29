"""Single snapshot for name search, category lookup and optional analogs."""
import json
import re
from functools import lru_cache
from pathlib import Path

FILE = Path(__file__).resolve().parents[2] / 'data/reference/syntetic/Product_Knowledge.json'


def version():
    stat = FILE.stat()
    return FILE, stat.st_mtime_ns, stat.st_size


@lru_cache(maxsize=1)
def load(snapshot):
    data = json.loads(snapshot[0].read_text('utf-8-sig'))
    for field in ('types', 'resolved', 'products', 'analog_rules'):
        if not isinstance(data.get(field), list):
            raise ValueError('Incomplete product knowledge: ' + field)
    return data


@lru_cache(maxsize=1)
def _cards(snapshot):
    lookup = {}
    sizes = {}
    for item in load(snapshot)['products']:
        key = _size_key(item['GoodName'])
        sizes[key] = None if key in sizes else item
        for value in (item.get('GoodName'), item.get('Articul'), item.get('Barcode')):
            if not value:
                continue
            name = ' '.join(value.casefold().replace('ё', 'е').split())
            if name in lookup:
                lookup[name] = None
            else:
                lookup[name] = item
    return lookup, sizes


def _size_key(name):
    return ' '.join(re.sub(r'\s*ø\s*(?=\d)', ' ', name.casefold().replace('ё','е')).split())


def source_card(name, snapshot):
    lookup, sizes = _cards(snapshot)
    key = ' '.join(name.casefold().replace('ё', 'е').split())
    return lookup[key] if key in lookup else sizes.get(_size_key(name))


def signature(name, snapshot):
    text = name.casefold().replace('ё', 'е').replace('cверло', 'сверло')
    text = re.sub(r'(?<=\d),(?=\d)', '.', text)
    text = re.sub(r'(?<=\d)\s*[xх*×]\s*(?=\d)', ' × ', text)
    text = re.sub(r'(?<=\d)\s*(мм|шт)\b', r' \1', text)
    text = ' '.join(re.sub(r'[,;"]', ' ', text).split())
    if re.search(r'\b(?:для сверла|для шпателя|чехол|держатель|насадка|запчасть|ремкомплект|без)\b', text):
        return None
    hits = []
    for rule in load(snapshot)['analog_rules']:
        if not all(re.search(p, text) for p in rule['requires']) or re.search(rule['exclude'], text):
            continue
        matches = list(re.finditer(r'(?<![\d.])' + rule['dimensions'], text))
        if len(matches) != 1 or text.count('×') != len(rule['fields']) - 1:
            continue
        values = list(zip(rule['fields'], matches[0].groups(), strict=True))
        for field, variants in rule.get('variants', {}).items():
            for value, pattern in variants.items():
                if re.search(pattern, text):
                    values.append((field, value))
                    break
        for label, pattern in rule.get('extra', {}).items():
            found = re.findall(pattern, text)
            if len(found) != 1:
                break
            values.append((label, found[0]))
        else:
            hits.append((rule['type_id'], rule['label'], tuple(values)))
    return hits[0] if len(hits) == 1 else None


def _profile(name, snapshot):
    from .name_fallback import _knowledge_profile, _vocabulary
    specific = signature(name, snapshot)
    if specific:
        tid, label, values = specific
        return tid, label, dict(values)
    # Package names in a liquid's description can also be standalone types.
    if re.match(r'^\s*(?:керосин|растворитель)\b', name, re.I):
        name = re.sub(r'\b(?:канистра|бутылка)\b', ' ', name, flags=re.I)
        name = re.sub(r'(?<=\d)\s*литр(?:а|ов)?\b', ' л', name, flags=re.I)
    info = _knowledge_profile(name, snapshot)
    if not info:
        return None
    tid, fields, numbers, details = info
    label = _vocabulary(snapshot)[0][tid]
    attributes = {k: ' / '.join(sorted(v)) for k,v in fields.items() if k != 'числа'}
    if numbers:
        attributes['маркировка'] = ' '.join(numbers)
    if tid in {'T1200','T0086','T0561'} and 'объём, мл' in attributes:
        remainder = re.sub(r'\d+(?:[.,]\d+)?\s*(?:мл|л)\b', '', name, flags=re.I)
        if not re.search(r'\d', remainder):
            attributes.pop('маркировка', None)
    if details:
        attributes['описание'] = ' '.join(details)
    return tid, label, attributes


@lru_cache(maxsize=2)
def _reviewed_rules(snapshot):
    rules = load(snapshot).get("document_matching", {}).get("reviewed_families", ())
    return [(re.compile(r["source"]), r) for r in rules]


@lru_cache(maxsize=16384)
def reviewed_family(name, snapshot):
    text = name.casefold().replace("ё", "е").strip()
    for pattern, rule in _reviewed_rules(snapshot):
        if pattern.search(text):
            return rule


def _family_attributes(text):
    text = text.casefold().replace("ё", "е").replace(",", ".")
    fields = {}
    for key, pattern in (
        ("серия", r"\bскм[- ]?\d+\b"),
        ("фасовка", r"(\d+)\s*шт\b"),
        ("масса", r"(\d+(?:\.\d+)?)\s*кг\b"),
        ("объём", r"(\d+)\s*(?:мл|ml|mn)\b"),
        ("мощность", r"(\d+)\s*(?:вт|w)\b"),
        ("диаметр", r"(?:ø\s*|\b0)(\d{2,3})\b|(?<![\d.])(\d{2,3})\s*мм\b"),
        ("квадрат", r"\b[13]/[248]\b"),
        ("цвет", r"\b(?:черн|бел|сер|зелен|красн|желт|син)"),
        ("марка", r"\b(?:расцвет|оптима|ресанта|tytan|идеал|crown|geviss)\b"),
    ):
        match = re.search(pattern, text)
        if match:
            fields[key] = next((g for g in match.groups() if g), match[0])
    return fields


def _ppr_dimensions(text, threaded):
    text = text.casefold()
    match = re.search(r"(?<!\w)[оø0]?([1-9]\d{1,2})\s*(?:[/хx-]\s*(\d+(?:/\d+)?))?", text)
    if not match:
        return {}
    fields = {"диаметр": match[1]}
    second = match[2]
    if threaded:
        if re.search(r"\b(?:мама|вн)\b", text):
            fields["резьба"] = "внутренняя"
        elif re.search(r"\b(?:папа|nana|нар)\b", text):
            fields["резьба"] = "наружная"
        if second:
            fields["дюймы"] = {"15":"1/2", "20":"3/4", "25":"1", "32":"1 1/4",
                                "40":"1 1/2", "50":"2"}.get(second, second)
    elif second:
        fields["отвод"] = second
    return fields


def family_options(name, cards, snapshot):
    """Prefer detailed family matches, retaining broad alternatives for review."""
    from rapidfuzz import fuzz
    rule = reviewed_family(name, snapshot)
    if not rule or not rule["target"]:
        return []
    pattern = re.compile(rule["target"])
    left = _family_attributes(name)
    ppr = rule.get("origin") == "catalog_18" and name.casefold().startswith("ppr ")
    threaded = rule["type_id"] in {"T0046", "T0285"}
    if ppr:
        left.update(_ppr_dimensions(name, threaded))
    options = []
    for card in cards:
        target = card["name"].casefold().replace("ё", "е")
        if card.get("service") or not pattern.search(target):
            continue
        right = _family_attributes(target)
        if ppr:
            right.update(_ppr_dimensions(target, threaded))
        if rule["type_id"] == "T0001":
            for values, text in ((left, name.casefold()), (right, target)):
                for key, regex in (("ток", r"\b(\d{1,4})\s*[аa]\b"),
                                   ("полюса", r"\b([1-4])\s*[рpпф]\b")):
                    match = re.search(regex, text)
                    if match:
                        values[key] = match[1]
        if rule["type_id"] == "T1582":
            for values, text in ((left, name.casefold()), (right, target)):
                match = re.search(r"\b(прям|углов)", text)
                if match:
                    values["форма"] = match[1]
        shared = left.keys() & right.keys()
        reasons = [rule["definition"]]
        score = 40 + .3 * fuzz.token_set_ratio(name.casefold(), target)
        if rule["type_id"] == "T0742":
            if "нитка" in name.casefold() and "веревоч" in target:
                score += 24
            if "сетк" in name.casefold() and "сетк" in target:
                score += 15
        if rule["type_id"] == "T0351":
            thickness = re.search(r"\bт\.(\d)(?:[,.](\d))?\b", name, re.I)
            if thickness and re.search(rf"\b{thickness[1]}{thickness[2] or '0'}\s*[*хx]", target):
                score += 24
                reasons.append("Совпадает толщина плиты")
        if rule["type_id"] == "T0050" and "ппр" in target:
            score += 18
        if rule["type_id"] == "T0194":
            for word in ("совков", "снег"):
                if word in name.casefold() and word in target:
                    score += 20
        if rule["type_id"] == "T1587":
            if re.search("мост|обвод", target):
                score += 25
            elif "фланц" in target or "рез." in target:
                score -= 18
        if rule["type_id"] == "T0343":
            lengths = [re.search(r"(\d{2,3})\s*мм", s, re.I) for s in (name, target)]
            if all(lengths):
                mm, other = [int(m[1]) for m in lengths]
                score -= min(30, abs(mm - other) / 4)
                reasons.append(f"Длина {mm} → {other} мм")
        if rule["type_id"] == "T0065" and re.search(r"\d\s*шт", name, re.I):
            if re.search("пачк|упак", card.get("unit") or "", re.I):
                score += 20
                reasons.append("Сверить число дюбелей в упаковке")
        if rule["type_id"] == "T0964":
            dn = re.search(r"[øо0](\d+)", name, re.I)
            inch = re.search(r'(\d+(?:/\d+)?)"', target)
            if dn and inch:
                nominal = {"1/2":15, "3/4":20, "1":25, "2":50}.get(inch[1])
                if nominal:
                    score -= min(35, abs(int(dn[1]) - nominal) * 1.5)
                    reasons.append(f"Условный проход {dn[1]} → {nominal}")
        if rule["type_id"] in {"T0007", "T0130"}:
            article = re.match(r"^(\d{3}-\d{4}-\d{3}|\d{5,})\b", name)
            if article and target.split()[0] == article[1]:
                score += 30
                reasons.append("Совпадает артикул")
        if rule["type_id"] == "T0978":
            size = re.search(r"\bр\.?\s*(\d{2})\b", name, re.I)
            other = re.search(r"\b(?:размер|р\.?)\s*(\d{2})\b", target)
            if size and other:
                delta = abs(int(size[1]) - int(other[1]))
                score += 20 if not delta else -5 * delta
                reasons.append(f"Размер обуви {size[1]} → {other[1]}" if delta else "Совпадает размер обуви")
        if rule["type_id"] == "T0962":
            grit = re.search(r"\((\d{2,3})\)", name)
            if grit and re.search(rf"\b[pр]{grit[1]}\b", target):
                score += 10
                reasons.append("Совпадает зернистость")
        if rule["type_id"] == "T0011":
            voltage = re.search(r"(\d{2,3})\s*[вv]\s*-\s*(\d{2,3})\s*[вv]", name, re.I)
            nominal = re.search(r"(\d{2,3})\s*[вv]\b", target)
            if voltage and nominal and int(voltage[1]) <= int(nominal[1]) <= int(voltage[2]):
                score += 22
                reasons.append("Напряжение в указанном диапазоне")
        if ppr and "дюймы" in shared:
            from fractions import Fraction
            try:
                sizes = [sum(Fraction(part) for part in side["дюймы"].split()) for side in (left, right)]
            except (ZeroDivisionError, ValueError):
                reasons.append("Проверить запись дюймового размера")
            else:
                score -= min(12, 10 * float(abs(sizes[0] - sizes[1])))
        if ppr and "резьба" in shared and left["резьба"] != right["резьба"]:
            score -= 32
        if rule["type_id"] == "T0001":
            if re.search(r"силов|болтов", name, re.I) and "силов" in target:
                score += 22
                reasons.append("Силовое исполнение")
            if "ток" in shared and left["ток"] != right["ток"]:
                a, b = sorted((int(left["ток"]), int(right["ток"])))
                score -= 15 * (1 - a / max(1, b))
        if rule["type_id"] == "T0014" and "гильза" in target:
            score -= 20
            reasons.append("Гильза вместо клеммника")
        for field in sorted(shared):
            if left[field] == right[field]:
                score += 9
                reasons.append(f"{field} совпадает ({left[field]})")
            else:
                if field in {"диаметр", "мощность", "масса", "объём"}:
                    a, b = sorted((float(left[field]), float(right[field])))
                    score -= 20 * (1 - a / max(1, b))
                else:
                    score -= 6
                reasons.append(f"{field} {left[field]} → {right[field]}")
        if rule["type_id"] == "T0613" and "конвектор" in target:
            score -= 14
            reasons.append("Масляный радиатор → конвектор")
        if rule["type_id"] == "T1066" and "трек" not in target:
            score -= 14
            reasons.append("Трековое крепление не подтверждено")
        if rule["type_id"] == "T0828" and "промышлен" in name.casefold() and "промышлен" not in target:
            reasons.append("Промышленное исполнение не подтверждено")
        if rule["type_id"] == "T0027" and "ванн" in target:
            reasons.append("Душевой поддон → ванна")
        if rule["type_id"] == "T0055" and "сварной" in name.casefold() and "сварной" not in target:
            reasons.append("Сварное соединение не подтверждено")
        options.append(dict(card, score=round(max(1, min(99, score)), 2),
                            origin="name_fallback", match_method="functional_analog",
                            requires_review=True, reasons=reasons))
    return sorted(options, key=lambda item: -item["score"])



def _describe(name, snapshot):
    name = re.sub(r'\bугловая\s+шлифмашина\b', 'угловая шлифовальная машина', name, flags=re.I)
    info = _profile(name, snapshot)
    rule = reviewed_family(name, snapshot)
    if rule:
        return (rule["type_id"], rule["label"], info[2] if info else {}) if rule["target"] else None
    if not info:
        return None
    tid, label, fields = info
    text = name.casefold().replace('ё', 'е').replace('cверло', 'сверло')
    if tid == 'T0418' or re.search(r'\bпереход(?:ник)?\s+кан(?:\.|ализационн\w*\b)', text):
        dimensions = re.search(r'(?<![\d.,])(?:ø\s*)?(\d+)\s*[/×хx-]\s*(\d+)\b', text)
        if dimensions:
            fields.pop('дюймы', None)
            fields.pop('маркировка', None)
            fields['первый диаметр, мм'], fields['второй диаметр, мм'] = dimensions.groups()
        return 'T0418', 'Канализационный переходник', fields
    if tid in {'T0109', 'T0644', 'T1022', 'T1082'}:
        surface = re.search(r'по (металлу|стеклу|кафелю|керамике|бетону|кирпичу|дереву)', text)
        if surface:
            fields['назначение'] = 'по ' + surface[1]
        kind = re.search(r'перовое|левиса|ступенчатое|форстнера', text)
        if kind:
            fields['исполнение'] = kind[0]
        diameter = re.search(r'(?<![\d.,])(\d+(?:[.,]\d+)?)\s*(?:мм\b|mm\b|[×хx*]\s*\d)', text)
        if diameter:
            fields['диаметр, мм'] = diameter[1].replace(',', '.')
            fields.pop('мм', None)
            fields.pop('маркировка', None)
        return 'T0109', 'Сверло', fields
    if tid in {'T0117', 'T0577'}:
        if 'фасадн' in text:
            fields['назначение'] = 'фасадный'
        if 'мм' in fields:
            fields['ширина, мм'] = fields.pop('мм')
        return 'T0117', 'Шпатель', fields
    if tid in {'T0280', 'T0873'}:
        return 'T0873', 'Кабельная стяжка', fields
    return tid, label, fields


@lru_cache(maxsize=2)
def _index(names, snapshot):
    groups = {}
    for pos, name in enumerate(names):
        info = _describe(name, snapshot)
        if info:
            tid, label, fields = info
            groups.setdefault(tid, []).append((pos, label, fields))
    return groups


def _similarity(left, right):
    if left == right:
        return 1.
    if not left or not right:
        return 0.
    if all(re.fullmatch(r'\d+(?:\.\d+)?', v) for v in (left,right)):
        a,b = sorted((float(left),float(right)))
        return a/b if b else 1.
    a,b = set(left.split()), set(right.split())
    return len(a & b)/len(a | b)



@lru_cache(maxsize=1)
def _relations(snapshot):
    data = load(snapshot)
    paths = {t['type_id']:tuple(t.get('ai_category_path', ())) for t in data['types']}
    paths['T0110'] = paths['T0642']
    paths['T0274'] = paths['T0109']
    relatives = {}
    for group in data['document_matching']['related_groups']:
        for tid in group:
            relatives.setdefault(tid,set()).update(group)
    return paths, relatives, data['document_matching']['weights']


def _words(name):
    return set(re.findall(r'[a-zа-я]{2,}', name.casefold().replace('ё','е'))) - {
        'по','на','для','из','со','мм','см','шт','мл','кг'}


def _purpose(text, fields):
    if fields.get('назначение'):
        return fields['назначение']
    match = re.search(r'\b(по|для)\s+([а-яa-z]+)', text.casefold().replace('ё','е'))
    return match[0] if match else ''


@lru_cache(maxsize=2)
def _pipe_index(names, snapshot):
    terms = load(snapshot)['document_matching'].get('pipe_terms', {})
    patterns = [(group, re.compile(r'\b(?:' + '|'.join(map(re.escape, words)) + r')\b'))
                for group, words in terms.items()]
    result = []
    for pos, name in enumerate(names):
        text = ' '.join(name.casefold().replace('ё','е').split())
        if re.search(r'кабел|электр|ремонтная муфта|шланг|сцеплен|автомоб|сверл|бит[ау]\b|патрон|шлиф|перфорат|адаптер|для муфт', text):
            continue
        group = next((g for g, pattern in patterns if pattern.search(text)), None)
        if not group:
            continue
        if group in ('соединение','переход') and not re.search(
                r'ппр|ppr|резьб|рез\.|компрес|кан\.|канализ|пнд|труб|латун|чугун|сантех|стальн|водопров|ду\s*\d|dn\s*\d', text):
            continue
        dimensions = re.sub(r'\s+\d+/\d+\s*$', '', text)
        size = re.search(r'(?<![\d/.,])\d{2,3}(?![\d.,]|\s*(?:шт|уп|pcs)\b)', dimensions)
        thread = re.search(r'\b(нар(?:уж\w*)?|вн(?:ут\w*)?)\.?\s*рез', text)
        result.append((pos, group, size[0] if size else '',
                       ('наружная' if thread[1].startswith('нар') else 'внутренняя') if thread else '',
                       'чугун' in text))
    return result


def _pipe_analogs(search, cards, names, snapshot):
    size = search.get('attributes', {}).get('диаметр, мм')
    thread = search.get('typical_thread')
    for pos, group, diameter, side, iron in _pipe_index(names, snapshot):
        if search['type_id'] == 'T1045':
            score = {'резьбовой патрубок': 54, 'сгон': 42, 'соединение': 28, 'переход': 20}[group]
        else:
            preferred = 'соединение' if search['type_id'] in ('T0046','T0047','T0416') else 'сгон'
            score = 43 if group == preferred else 24
        reasons = [search['purpose'], group]
        if size:
            score += 25 * _similarity(size, diameter)
            reasons.append(f"Размер {size} → {diameter or '?'}")
        if side:
            score += 12 if side == thread else 4
            reasons.append('Резьба — ' + side)
        if search.get('material_hint') == 'чугун' and iron:
            score += 4
            reasons.append('Чугун по категории Торгсофт')
        score = round(score, 2)
        reasons.insert(0, f'Аналог по документам · сходство {score:g} из 100')
        yield pos, dict(cards[pos], origin='name_fallback', match_method='functional_analog',
                        requires_review=True, score=score, reasons=reasons)


def _hose_analogs(name, cards):
    """Document alternatives only. A nominal marking does not prove thread compatibility."""
    external = bool(re.search(r'\bпапа\b', name, re.I))
    internal = bool(re.search(r'\bмама\b', name, re.I))
    size = re.search(r'ø\s*(\d+)\b', name, re.I)
    for pos, card in enumerate(cards):
        text = card['name'].lower().replace('ё','е')
        fitting = re.search(r'\bштуцер\w*\b', text)
        if not fitting and not ('шланг' in text and re.search(r'соединител|муфт|адаптер', text)):
            continue
        score = 36 if fitting else 22
        reasons = ['Штуцер' if fitting else 'Соединение шланга']
        if re.search(r'адаптер|переходник', text):
            score += 5
        side = re.search(r'\b(внешн|наружн|внутр)\w*\s+резьб', text)
        if side:
            outside = side[1] != 'внутр'
            reasons.append('Наружная резьба' if outside else 'Внутренняя резьба')
            if external or internal:
                score += 18 if outside == external else -8
        if size and re.search(r'(?:ø|ду|dn)\s*'+size[1]+r'\b', text):
            score += 15
        else:
            reasons.append('Размер требует проверки')
        reasons.insert(0, f'Аналог по документам · сходство {score} из 100')
        yield pos, dict(card, origin='name_fallback', match_method='functional_analog',
                        requires_review=True, score=score, reasons=reasons)


def analogs(query, cards, snapshot):
    from .attribute_rank import adjustment, size_priority
    from .name_fallback import profile
    source = source_card(query, snapshot)
    name = source['GoodName'] if source else query
    search = (source or {}).get('search_profile', {})
    info = _describe(name, snapshot)
    text = name.casefold().replace('ё', 'е')
    # These relations are for operator review only, never for product identity.
    drain = bool(re.search(r'\bслив\s+раздвижн\w*\s+для\s+унитаза\b', text))
    if drain and not info:
        info = ('', 'Раздвижной слив для унитаза', {})
    if not info and re.match(r'^\s*костюм\s+зимн', text):
        info = ('T0254', 'Костюм рабочий', {})
    if not info and re.search(r'\b[её]рш\b.*\b(?:мама|папа|муфта)\b', name, re.I):
        info = _describe(re.sub(r'\b[её]рш\b', 'Ёрж', name, flags=re.I), snapshot)
    if not info and search.get('type_id') and search.get('type'):
        info = search['type_id'], search['type'], {}
    hinted = not info
    if hinted and (search.get('category_hint') or search.get('related_type_ids')):
        info = '', name, {}
    if not info:
        return []
    tid, label, fields = info
    derived = dict(search.get('attributes', {}))
    if search.get('family') == 'Трубопроводные фитинги':
        # Compare extracted diameter in the pipe ranker, not twice as a marking.
        derived.pop('диаметр, мм', None)
    fields = {**search.get('description_attributes', {}), **derived, **fields}
    paths, relatives, weights = _relations(snapshot)
    path = paths.get(tid)
    names = tuple(c['name'] for c in cards)
    groups = _index(names, snapshot)
    words = _words(name)
    purpose = _purpose(name, fields)
    brand = profile(name,label)[1].get('бренд', set())
    ranked = {}
    related = set(search.get('related_type_ids', ()))
    hint = search.get('category_hint', {}).get('type_id')
    peers = set(search.get('category_peers', ()))
    aliases = [ _words(a) for a in search.get('aliases', ()) if len(a) >= 4 ]
    broad = search.get('purpose')
    if not source and snapshot:
        purposes = load(snapshot)['document_matching'].get('type_purposes', {})
        broad = purposes.get(tid)
        if broad:
            related.update(key for key,value in purposes.items() if value == broad)
    for other, entries in groups.items():
        evidence = ''
        if drain and other != 'T0027':
            continue
        target_path = paths.get(other)
        same_branch = bool(path and target_path and path[:2] == target_path[:2])
        same_leaf = same_branch and path == target_path
        if drain:
            proximity = .32
            evidence = 'Сливная арматура, другое назначение'
        elif tid == 'T0258' and 'треугольник' in text and other in {'T0656', 'T0657', 'T1128'}:
            proximity = .72
            evidence = 'Разметка и измерение углов'
        elif other == tid:
            proximity = 1.
        elif {other, tid} == {'T0109','T0274'}:
            proximity = .5
        elif other in relatives.get(tid, ()):
            proximity = .38
        elif same_leaf:
            proximity = .8
        elif same_branch:
            proximity = .22
        elif other == hint:
            proximity = .42
            evidence = 'Предполагаемый тип по категории Торгсофт'
        elif other in related:
            proximity = .24 if hinted else .34
            evidence = 'Общее назначение группы — ' + (broad or label)
        elif other in peers:
            proximity = .16
            evidence = 'Соседний тип в категории Торгсофт'
        else:
            continue
        for pos, target_label, target in entries:
            candidate = cards[pos]['name']
            target_text = candidate.casefold().replace('ё', 'е')
            target_words = _words(candidate)
            name_score = len(words & target_words)/max(1,len(words))
            if other == tid and any(a and a <= target_words for a in aliases):
                name_score = max(name_score, .55)
            target_purpose = _purpose(candidate, target)
            target_brand = profile(candidate,target_label)[1].get('бренд', set())
            differences = []
            if other != tid:
                differences.append(f'тип {label} → {target_label}')
            if purpose and purpose != target_purpose:
                differences.append(f"назначение {purpose} → {target_purpose or '?'}")
            values = []
            for k,left in fields.items():
                if k in ('назначение','бренд','описание'):
                    continue
                right = target.get(k)
                values.append(_similarity(left,right))
                if left != right:
                    differences.append(f"{k} {left} → {right or '?'}")
            if brand and brand != target_brand:
                differences.append("производитель " + ', '.join(sorted(brand)) + " → " +
                                   (', '.join(sorted(target_brand)) or '?'))
            parts = dict(type=proximity, name=name_score,
                         purpose=float(purpose == target_purpose) if purpose else None,
                         attributes=sum(values)/len(values) if values else None,
                         category=(1 if other == tid or same_leaf else .7 if same_branch else 0),
                         brand=float(bool(brand & target_brand)) if brand else None)
            active = {k:v for k,v in parts.items() if v is not None}
            score = round(100 * sum(weights[k]*v for k,v in active.items()) /
                          sum(weights[k] for k in active), 2)
            delta, details = adjustment(name, candidate)
            if details and other == tid:
                change = delta * (100-score)/100 if delta > 0 else delta
                score = round(max(0, min(100, score + change)), 2)
                differences.extend(details)
                if size_priority(name, candidate):
                    score = round(score + (100 - score) * .5, 2)
            if drain and 'гофр' in target_text:
                score += 6
                differences.append('Гофрированный слив')
            if tid == 'T0145' and 'мощность, Вт' in fields and re.search(r'\bsds\b|хвостовик', target_text):
                score = min(score, 15)
                differences.insert(0, 'Насадка для смешивания вместо электроинструмента')
            if tid == 'T0254' and 'зимн' in text and 'летн' in target_text:
                score = min(score, 35)
                differences.insert(0, 'Зимний → летний')
                sizes = re.findall(r'\b\d{2}\s*[-–]\s*\d{2}\b', text)
                if sizes and sizes[0] in target_text:
                    score += 8
                    differences.append('Размер совпадает')
            reasons = [f'Аналог по документам · сходство {score:g} из 100',target_label]
            if evidence:
                reasons.append(evidence)
            reasons.extend(differences or ['Сверить описание перед выбором'])
            ranked[pos] = dict(cards[pos], origin='name_fallback', match_method='functional_analog',
                               semantic_type_id=other, requires_review=True, score=score,
                               reasons=reasons, expanded_profile=bool(evidence))
    if search.get('family') == 'Трубопроводные фитинги':
        for pos, item in _pipe_analogs(search, cards, names, snapshot):
            if pos not in ranked or ranked[pos]['score'] < item['score']:
                ranked[pos] = item
    if tid == 'T0948':
        for pos, item in _hose_analogs(name, cards):
            if pos not in ranked or ranked[pos]['score'] < item['score']:
                ranked[pos] = item
    return sorted(ranked.values(),key=lambda c: -c['score'])


def _branch(card):
    path = card.get('category_path', [])
    return tuple(' '.join(part.casefold().replace('ё', 'е').split()) for part in path[1:])


@lru_cache(maxsize=2)
def _branch_links(snapshot, classified_version):
    """Use only distinct, unambiguous names from trusted 1C classifications."""
    from collections import Counter, defaultdict
    from .category_index import _load
    data = load(snapshot)
    names = defaultdict(set)
    for entry in _load(*classified_version).values():
        if entry:
            names[entry[0].replace('ё', 'е')].add(entry[1][-1])
    votes = defaultdict(set)
    for product in data['products']:
        name = ' '.join(product['GoodName'].casefold().replace('ё', 'е').split())
        path = _branch(product)
        if len(path) < 2 or len(names.get(name, ())) != 1 or not source_card(name, snapshot):
            continue
        for depth in range(2, len(path)+1):
            votes[path[:depth]].add((name, next(iter(names[name]))))
    links = {}
    for path, samples in votes.items():
        leaf, count = Counter(leaf for _, leaf in samples).most_common(1)[0]
        if count >= 2 and count / len(samples) >= .8:
            links[path] = (leaf,)
    for path, leaves in data['document_matching'].get('category_links', {}).items():
        links[tuple(path.casefold().replace('ё','е').split('/'))] = tuple(leaves)
    return links


def category_analogs(query, index, snapshot, eligible):
    from . import category_index as ci
    from .name_fallback import normalize
    source = source_card(query, snapshot)
    path = _branch(source) if source else ()
    database = index.get('database_id')
    if len(path) < 2 or str(database).casefold() != ci.CLASSIFIED_DATABASE:
        return []
    f = ci.CLASSIFIED_FILE
    stat = f.stat()
    links = _branch_links(snapshot, (str(f.resolve()), stat.st_mtime_ns, stat.st_size))
    branch = next((path[:i] for i in range(len(path), 1, -1) if path[:i] in links), None)
    leaves = links.get(branch, ())
    if not leaves:
        return []
    cards = index['items']
    assigned = ci.assignments(cards, database)
    context = ' '.join([source['GoodName'], source.get('Description',''), *path[2:]])
    words = _words(context)
    numbers = re.findall(r'\d+(?:\.\d+)?', normalize(source['GoodName']))
    ranked = []
    for card in cards:
        target = assigned.get(str(card.get('id') or card.get('code')))
        if not target or target[-1] not in leaves or (eligible and not eligible(card)):
            continue
        name = card['name']
        overlap = words & _words(name + ' ' + target[-1])
        digits = re.findall(r'\d+(?:\.\d+)?', normalize(name))
        sizes = sum(n in digits for n in numbers) / max(1, len(numbers))
        material = ('фитинги металлические' in path and
                    re.search(r'латун|сталь|стальн|чугун|бронз|металл', name.casefold()))
        score = round(15 + 45*len(overlap)/max(1,len(words)) + 25*sizes + (15 if material else 0), 2)
        reasons = [f'По категории · сходство {score:g} из 100',
                   'Торгсофт — ' + ' → '.join(source['category_path'][1:len(branch)+1]),
                   '1С — ' + target[-1]]
        if overlap:
            reasons.append('Общие слова — ' + ', '.join(sorted(overlap)))
        if numbers:
            reasons.append('Числа ' + '/'.join(numbers) + ' → ' + ('/'.join(digits) or '?'))
        ranked.append(dict(card, score=score, origin='name_fallback', match_method='category_analog',
                           requires_review=True, reasons=reasons))
    return sorted(ranked, key=lambda x: -x['score'])
