"""Compare labelled properties instead of treating every number as a size."""
import re
from functools import lru_cache

NUM = r'\d+(?:\.\d+)?'


@lru_cache(maxsize=16384)
def features(name):
    t = re.sub(r'(\b[pр]\d+),(?=\d)', r'\1 ', name.casefold().replace('ё', 'е'))
    t = re.sub(r'(?<=\d),(?=\d)', '.', t)
    result = {}

    def number(field, pattern):
        found = re.search(pattern, t)
        if found:
            result[field] = float(found[1])

    def variant(field, choices):
        for value, pattern in choices.items():
            if re.search(pattern, t):
                result[field] = value
                break

    pair = re.search(r'(?<![\d.])(' + NUM + r')\s*[×хx*]\s*(' + NUM + r')(?![\d.])', t)
    if re.search(r'\b(?:болгарка|ушм|углошлифовальная машина|угловая шлиф(?:машина|овальная машина))\b', t):
        number('диаметр диска, мм', r'ø\s*(\d{2,3})\b')
        if 'диаметр диска, мм' not in result:
            number('диаметр диска, мм', r'(?<![\d.])(\d{2,3})\s*мм\b')
    elif re.search(r'\bбита\b', t):
        number('головка, мм', r'\b[нh](\d{1,2})\b')
        if 'головка, мм' not in result:
            number('головка, мм', r'\b(\d{1,2})-ка\b')
    elif re.search(r'\bотвод\b', t):
        number('диаметр, мм', r'(?:ø\s*|\bсерый\s+)(\d{2,3})\b')
    elif 'кабель' in t or 'провод ' in t:
        variant('марка кабеля', {s:r'\b'+s+r'\b' for s in ('ввг','кг','кгтп','пвс','шввп','сип')})
        if pair:
            result['жилы'], result['сечение'] = map(float, pair.groups())
    elif re.search(r'\b(?:труба|трубы)\b', t):
        variant('материал трубы', {'ППР':r'\b(?:ппр|ppr)\b','ПНД':r'\bпнд\b','сталь':r'стальн'})
        number('PN', r'\bpn\s*(\d+)\b')
        number('диаметр, мм', r'(?:ø\s*|\bpn\s*\d+\s*\)?\s+)(\d{2,3})\b')
    elif 'фанера' in t:
        number('толщина, мм', r'(?:\bт\.\s*|(?<![\d.]))('+NUM+r')\s*(?:мм\b|\()')
        if pair:
            sides = sorted(map(float, pair.groups()))
            if 0 < sides[0] and sides[1] < 5:
                sides = [round(s*1000) for s in sides]
            if sides[0] >= 100:
                result['ширина листа, мм'], result['длина листа, мм'] = sides
    elif re.search(r'\b(?:болт|диск|хомут|круг|стяжка)\b', t) and pair:
        result['первый размер'], result['второй размер'] = map(float, pair.groups())
    elif re.search(r'шланг|плоскогубц|пассатиж|кисть|сверло|диск|круг|хомут|электрод', t):
        if 'сверло' in t and pair:
            # "16.0 х 178 мм" / "0.9 х 32 мм": the first component is the
            # cutting diameter, the second is the flute/overall length.  Taking
            # the first "мм" value previously compared a 17 mm drill with the
            # 178 mm length as if it were the drill size.
            result['первый размер'] = float(pair[1])
            result.setdefault('диаметр, мм', float(pair[1]))
        else:
            number('первый размер', r'ø\s*('+NUM+r')\b')
            if 'первый размер' not in result:
                number('первый размер', r'(?<![\d./-])('+NUM+r')\s*(?:мм|mm)\b')
    if 'подводка' in t:
        number('длина, см', r'('+NUM+r')\s*см\b')
    if 'круг' in t:
        number('зернистость', r'\b[pр](\d+)\b')
    if re.search('розетк|вилка|колодка', t):
        variant('заземление', {'без':r'\bб/з|без зазем', 'с':r'\bс/з|с зазем'})
    if re.search('муфт|американк|адаптер|штуцер', t):
        variant('резьба', {'внутренняя':r'\bмама\b|\bвн(?:ут\w*)?\.?\s*рез',
                            'наружная':r'\bпапа\b|\b(?:нар|внеш)\w*\.?\s*рез'})
        inch = re.search(r'(?<![\d/])(?:(\d+)\s+)?(\d+)/(\d+)\s*"', t)
        if inch and int(inch[3]):
            result['резьба, дюймы'] = float(inch[1] or 0) + int(inch[2])/int(inch[3])
        else:
            number('резьба, дюймы', r'(?<![\d/])(\d+)\s*"')
    if 'пистолет' in t:
        variant('назначение', {'пена':r'\bпен[ауы]\b','герметик':r'герметик','полив':r'полив'})
    if 'силикон' in t:
        variant('исполнение', {'универсальный':'универсальн', 'санитарный':'санитарн'})
    if 'краска' in t or 'эмаль' in t:
        variant('цвет', {s:r'\b'+s[:-2]+r'(?:ая|ый|ое|яя|ий|ой)\b' for s in (
            'красный','белый','черный','желтый','зеленый','коричневый','золотой','синий','серый')})
        variant('покрытие', {'аэрозоль':'аэрозол','интерьер':'интерьер','силикон':'силикон','эмаль':'эмаль'})
        number('масса, кг', r'('+NUM+r')\s*кг\b')
        number('объём, мл', r'('+NUM+r')\s*мл\b')
    return result


def adjustment(source, target):
    left, right = features(source), features(target)
    points, reasons = 0., []
    for key, a in left.items():
        b = right.get(key)
        if b is None:
            continue
        weight = .25 if key == 'цвет' else 1
        if a == b:
            points += 18 * weight
            reasons.append(f'{key} совпадает ({a})')
        else:
            ratio = min(a,b)/max(a,b) if isinstance(a,(int,float)) else 0
            points += (20*ratio-13) * weight
            label, _, unit = key.partition(', ')
            if isinstance(a,(float,int)):
                reasons.append(f'{label} {a:g} → {b:g} {unit}'.strip())
            else:
                reasons.append(f'{key} {a} → {b}')
    return points/max(1, len(left))**.5, reasons


def dimensional_distance(source, target):
    """Compare only like dimensions within a specific product family."""
    s, t = source.casefold(), target.casefold()
    if all('сверло' in text and 'по металлу' in text for text in (s,t)):
        diameter = re.search(r'ø\s*(\d+(?:[.,]\d+)?)(?=\s*(?:мм|\(|$))', s)
        if not diameter:
            diameter = re.search(r'по металлу\s+(?:кобальтовое\s+)?(\d+(?:[.,]\d+)?)\s*(?:мм|\(шт)', s)
        size = re.search(r'(?<![\d.])(\d+(?:[.,]\d+)?)\s*[хx×*]\s*\d+\.?\d*\s*мм', t)
        if diameter and size:
            return abs(float(diameter[1].replace(',', '.')) - float(size[1].replace(',', '.')))
    if re.search(r'\bшуруп\b.*(?:метал\s*/\s*метал|пресс?\s*шайба)', s):
        length = re.search(r'\b(\d{2,3})\b', s)
        match = re.search(r'\bшуруп\b.*?\b[мm]\d+\s*[хx*]\s*(\d+)\b', t)
        if length and match:
            return abs(int(length[1]) - int(match[1]))
    if 'отрезной' in s and 'диск' in s and 'по металлу' in s:
        if not all(w in t for w in ('отрезной', 'диск', 'по металлу')):
            return None
        key = 'первый размер'
    elif re.search(r'\bбита\b', s) and re.search(r'\bбита\b', t):
        key = 'головка, мм'
    elif re.search(r'\bотвод\b', s) and re.search(r'\bотвод\b', t):
        if re.search(r'\bкан(?:\.|ализац)', t) and not re.search(r'\bкан(?:\.|ализац)', s):
            return None
        key = 'диаметр, мм'
    else:
        return None
    a, b = features(source).get(key), features(target).get(key)
    if a and b:
        return abs(a-b)


def size_priority(source, target):
    """Prefer a known tool length or cutting diameter within the same use."""
    if not re.search(r'\b(?:плоскогубцы|пассатижи|диск\s+отрезной|отрезной\s+диск)\b', source, re.I):
        return 0
    size = features(source).get('первый размер')
    if not size or features(target).get('первый размер') != size:
        return 0
    use = re.search(r'\bпо\s+([а-яё]+)', source.casefold())
    return int(not use or use[0] in target.casefold())


def ranked(query, items):
    """Preserve the prior price tie-break and the exact identity priority."""
    if not features(query):
        return items
    from .name_fallback import normalize
    key = normalize(query)
    def priority(item):
        name = item['name']
        return (item.get('match_method') == 'catalog_identity', key == normalize(name),
                float(item.get('score') or 0) + adjustment(query, name)[0])
    return sorted(items, key=priority, reverse=True)
