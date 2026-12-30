"""Product identity checks for initial 1C proposals, independent of stock and price."""
import re
from functools import lru_cache

from . import product_knowledge as knowledge
from .name_fallback import normalize, _vocabulary


@lru_cache(maxsize=16384)
def _identity(text, version):
    # A host product or packing description is not the item for sale.
    head = re.split(r'\b(?:для|под|на|угол заточки)\b|\(', text.casefold().replace('ё','е'), maxsplit=1)[0]
    words = normalize(head.replace('_', ' ')).split()
    labels, phrases, _, longest = _vocabulary(version)
    info = knowledge._describe(text, version)
    card = knowledge.source_card(text, version) or {}
    tid = (info[0] if info else card.get('search_profile', {}).get('type_id'))
    if not tid:
        for i in range(len(words)):
            for size in range(min(longest, len(words)-i), 0, -1):
                found = phrases.get(' '.join(words[i:i+size]))
                if found and len(found) == 1:
                    tid = next(iter(found))
                    break
            if tid:
                break
    terms = {w for w in normalize(labels.get(tid, '')).split()
             if len(w) >= 3 and not w.endswith(('ый','ая','ое','ые','ий','ого','ной'))}
    return tid, words, terms


def _forms(word):
    yield word
    if len(word) >= 5 and word.endswith(('ы','и')):
        yield word[:-1]


_CONFLICTS = (
    (r'пистолет', (r'пен[ауы]\b|пенн\w*', r'герметик\w*', r'полив\w*|орошен\w*', r'клеев\w*')),
    (r'(?:хомут|стяжк)\w*', (r'металл\w*|железн\w*|одноболтов\w*|червячн\w*',
                              r'нейлон\w*|пластиков\w*')),
    (r'костюм\w*', (r'зимн\w*', r'летн\w*')),
    (r'лопат\w*', (r'снег\w*', r'штыков\w*')),
    # Automotive oil/air/fuel/gas filters must not replace plumbing/PPR filters.
    (r'фильтр\w*', (r'маслян\w*|топливн\w*|воздушн\w*|салон\w*|газов\w*|пропан\w*',
                    r'ppr\w*|ппр\w*|полипропилен\w*|\bводян\w*|\bдля воды\b|'
                    r'грубой очистки|сетчат\w*|магистральн\w*|кос(?:ой|ая|ые)|грязев\w*')),
    # Core/twist drills, saws, cutting discs and metal scissors are distinct
    # tools even when they share a material or the word "по металлу".
    (r'(?:коронк|[сc]верл|пил(?!оматериал)|бензопил|электропил|ножовк|ножниц|диск)',
     (r'коронк\w*', r'[сc]верл\w*',
      r'(?:пил(?!оматериал)\w*|бензопил\w*|электропил\w*|ножовк\w*)',
      r'ножниц\w*', r'диск\w*')),
    # A sealing/cartridge mesh is not construction, corner or fiberglass mesh.
    (r'сетк\w*', (r'ка?р?тридж\w*|фильтр\w*|уплотн\w*',
                  r'углов\w*|стеклоткан\w*|штукатурн\w*|малярн\w*|дорожн\w*|'
                  r'рабиц\w*|сварн\w*|кладочн\w*|фасадн\w*|бетонн\w*')),
    # Circular/electric saws are not garden, hand or recipro saws.
    (r'(?:пил\w*|бензопил\w*|электропил\w*)',
     (r'дисков\w*|циркулярн\w*|электрическ\w*|торцовочн\w*|электропил\w*',
      r'садов\w*|ручн\w*|ножовк\w*|бензин\w*|сабельн\w*|цепн\w*')),
    # Welding gas/oxygen hoses are not garden/water hoses.
    (r'шланг\w*', (r'газов\w*|кислород\w*|ацетилен\w*|сварочн\w*|пропан\w*',
                   r'поливочн\w*|полив\w*|садов\w*|орошен\w*|водопроводн\w*|душев\w*|сливн\w*')),
    # Jigsaw blades differ from sabre/hand saw, scythe, putty and garden blades.
    (r'полотн\w*', (r'(?:электро)?лобзик\w*',
                    r'сабельн\w*|ножовочн\w*|ножовк\w*|рессорн\w*|шпател\w*|шпатл?\w*|'
                    r'\bшп\w*|черен\w*|лопат\w*|кос\w*|кельм\w*|артель\w*')),
)


_VALVE_WORD = re.compile(r'\bкран\w*', re.I)
_PIPE_WORD = re.compile(r'\bтруб\w*', re.I)


def _valve_pipe_conflict(source, target):
    """A valve is not a pipe; a mixed query mentioning a valve still prefers a valve."""
    source_valve, target_valve = bool(_VALVE_WORD.search(source)), bool(_VALVE_WORD.search(target))
    source_pipe, target_pipe = bool(_PIPE_WORD.search(source)), bool(_PIPE_WORD.search(target))
    return ((source_valve and not target_valve and target_pipe)
            or (target_valve and not source_valve and source_pipe))


def conflicting_use(source, target):
    if _valve_pipe_conflict(source, target):
        return True
    for kind, variants in _CONFLICTS:
        if not all(re.search(r'\b'+kind, text, re.I) for text in (source, target)):
            continue
        left, right = ({v for v in variants if re.search(r'\b(?:'+v+r')', text, re.I)}
                       for text in (source, target))
        if left and right and left.isdisjoint(right):
            return True
    return False


def compatible(source, target, version):
    if not source or not target:
        return False
    if normalize(source) == normalize(target):
        return True
    if conflicting_use(source, target):
        return False
    # Motor power on a tool and a shank on a standalone accessory are opposing signals.
    if (re.search(r'\d\s*(?:к?вт|kw|w)\b', source, re.I)
            and re.search(r'хвостовик|насадк|\bsds\b', target, re.I)
            and not re.search(r'\d\s*(?:к?вт|kw|w)\b', target, re.I)):
        return False
    left, a, nouns = _identity(source, version)
    right, b, other = _identity(target, version)
    if left and left == right:
        return True
    # Distinct dictionary entries can denote singular/plural or a qualified subtype.
    if nouns & other and left and right:
        # A multi-word alias must occur in both product titles.
        phrases = _vocabulary(version)[1]
        if any(left in phrases.get(x+' '+y, ()) or right in phrases.get(x+' '+y, ())
               for x,y in set(zip(a,a[1:])) & set(zip(b,b[1:]))):
            return True
    if {form for w in nouns.intersection(a) for form in _forms(w)} & {
            form for w in other.intersection(b) for form in _forms(w)}:
        return True
    if a and b and a[0] == b[0] and a[0] in (nouns | other):
        return True
    if left and right:
        return False
    # If parsing failed, require a shared product word, not an arbitrary substring.
    if nouns or other:
        return bool(nouns.intersection(a,b) or other.intersection(a,b))
    return bool(a and b and a[0] == b[0] and re.fullmatch('[а-я]{3,}', a[0]))
