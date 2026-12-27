"""Read-only category assignments, scoped to the classified 1C database."""
from functools import lru_cache
from pathlib import Path
import re
import unicodedata
from . import product_knowledge as knowledge

CLASSIFIED_FILE = Path(__file__).resolve().parents[2] / 'data' / 'reference' / '1c_ref' / '1C_classified_2026-10-16.xlsx'
CLASSIFIED_DATABASE = 'buh_kz_01'
UNCLASSIFIED = 'Без категории / требует проверки'


def _name(value):
    return re.sub(r'\s+', ' ', unicodedata.normalize('NFKC', str(value or '')).strip()).casefold()


@lru_cache(maxsize=4)
def _load(path, modified_ns, size):
    from openpyxl import load_workbook
    workbook = load_workbook(path, read_only=True, data_only=True)
    try:
        rows = workbook.worksheets[0].iter_rows(values_only=True)
        headers = next(rows)
        result = {}
        for values in rows:
            row = dict(zip(headers, values))
            code = str(row.get('Код 1С') or '').strip()
            if not code or code in result:
                if code:
                    result[code] = None
                continue
            if (_name(row.get('needs_review')) != 'нет'
                    or _name(row.get('classification_confidence')) != 'высокая'):
                result[code] = None
                continue
            parts = tuple(str(row.get(field) or '').strip() for field in ('category', 'subcategory', 'product_type'))
            result[code] = (_name(row.get('Название 1С')), parts) if all(parts) else None
        return result
    finally:
        workbook.close()





@lru_cache(maxsize=2)
def _semantic_index(version):
    data = knowledge.load(version)
    by_id, phrases, products = {}, {}, {}
    def add(index, text, value):
        key = _name(text).replace('ё', 'е')
        if key and index.setdefault(key, value) != value:
            index[key] = None
    for item in data['types']:
        parts = tuple(item.get('ai_category_path', ()))
        if len(parts) != 3:
            continue
        by_id[item['type_id']] = parts
        for phrase in [item['canonical_term'], *item.get('aliases', ())]:
            if re.fullmatch(r'[\w /-]+', phrase):
                add(phrases, phrase, parts)
    for item in data['resolved']:
        parts = by_id.get(item.get('type_id'))
        add(products, item['name'], parts)
        if parts:
            add(phrases, item['name'], parts)
    return products, phrases


def _semantics():
    try:
        return _semantic_index(knowledge.version())
    except (OSError, ValueError, KeyError, TypeError):
        return {}, {}


def assignments(stock, database_id, path=None):
    products = _semantics()[0] if path is None else {}
    path = Path(path or CLASSIFIED_FILE)
    if str(database_id or '').strip().casefold() != CLASSIFIED_DATABASE or not path.is_file():
        return {}
    stat = path.stat()
    classified = _load(str(path.resolve()), stat.st_mtime_ns, stat.st_size)
    output = {}
    for item in stock:
        code = str(item.get('code') or item.get('id') or '').strip()
        value = classified.get(code)
        if value and value[0] == _name(item.get('name')):
            output[str(item.get('id') or code)] = value[1]
        elif code and code not in classified:
            parts = products.get(_name(item.get('name')).replace('ё', 'е'))
            if not parts and products and item.get('name'):
                try:
                    snapshot = knowledge.version()
                    info = knowledge._describe(item['name'], snapshot)
                    if info:
                        parts = knowledge._relations(snapshot)[0].get(info[0])
                except (OSError, ValueError, KeyError, TypeError):
                    pass
            if parts:
                output[str(item.get('id') or code)] = parts
    return output


def options(stock, database_id, path=None):
    assigned = assignments(stock, database_id, path)
    paths = set()
    for parts in assigned.values():
        paths.update(parts[:level] for level in (1, 2, 3))
    return [dict(label=' → '.join(parts), path=list(parts)) for parts in sorted(paths)] + [dict(label=UNCLASSIFIED, path=[UNCLASSIFIED])]


def filter_stock(stock, database_id, selected, path=None):
    if not selected:
        return list(stock)
    if isinstance(selected, str):
        term = _name(selected)
        if not term:
            return list(stock)
        assigned = assignments(stock, database_id, path)
        semantic = _semantics()[1].get(term.replace('ё', 'е')) if path is None else None
        return [item for item in stock
                if (semantic and assigned.get(str(item.get('id') or item.get('code'))) == semantic)
                or any(term in _name(part) for part in assigned.get(str(item.get('id') or item.get('code')), ()))]
    if not isinstance(selected, list) or not 1 <= len(selected) <= 3 or any(not isinstance(part, str) or not part for part in selected):
        raise ValueError('Выберите категорию из списка')
    assigned = assignments(stock, database_id, path)
    allowed = {tuple(item['path']) for item in options(stock, database_id, path)}
    if tuple(selected) not in allowed:
        raise ValueError('Выбранная категория недоступна для этой базы')
    return [item for item in stock if (str(item.get('id') or item.get('code')) not in assigned if selected == [UNCLASSIFIED]
            else assigned.get(str(item.get('id') or item.get('code')), ())[:len(selected)] == tuple(selected))]
