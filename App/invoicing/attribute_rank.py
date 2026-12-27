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
    if 'кабель' in t or 'провод ' in t:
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
