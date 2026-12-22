"""Build reports/fast_grid.html from gate and fullgate CPU benchmarks.

Run with the project venv from the repository root:
  python scripts/benchmark_cpu_routes.py gate 5 tuned screen
  python scripts/benchmark_cpu_routes.py fullgate 3 tuned screen
  python scripts/report_fast_grid.py
"""
from collections import Counter
from html import escape
import json
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ROUTES = {'base': 'Исходный алгоритм', 'tuned': 'Геометрия без отбора',
          'screen': 'Геометрия с отбором'}
DECISIONS = {
    'geometry': 'Геометрия принята', 'vertical_profile': 'Нет пяти длинных границ',
    'broken_rows': 'Разрывы строк', 'uneven_columns': 'Разная длина столбцов',
    'shape_or_edge': 'Пропорции или край кадра', 'table_count': 'Нет единственной таблицы',
    'profile_failed': 'Отказ при сборке', 'grid_failed': 'Отказ при проверке сетки',
    'total_failed': 'Не найден итог',
}


def table(head, rows):
    header = ''.join(f'<th>{escape(k)}</th>' for k in head.split('|'))
    body = ''.join('<tr>'+''.join(f'<td>{escape(str(x))}</td>' for x in row)+'</tr>' for row in rows)
    return f'<div><table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></div>'


def mismatch(a, b):
    return (any(a[k] != b[k] for k in ('state', 'rows', 'cols')) or
            a['total']['state'] != b['total']['state'])


def difference(a, b):
    if mismatch(a, b):
        return None
    if not a['cells']:
        return 0.
    return np.linalg.norm(np.asarray(a['cells']) - np.asarray(b['cells']), axis=-1).max()


def section(tag, title):
    raw = json.loads((Path(os.environ['TEMP'])/f'cpu38_{tag}.json').read_text('utf8'))
    data, files = raw['data'], raw['files']
    count = len(files)
    repeats = len(data['base']) // count
    old, plain, new = (data[k] for k in ROUTES)
    assert all(len(rows)==count*repeats for rows in data.values())
    assert all(r['routing'] for r in new)
    timings = {k: np.array([r['ms'] for r in data[k]]).reshape(repeats,count) for k in ROUTES}
    med = {k: np.median(v, axis=0) for k,v in timings.items()}
    dec = [r['routing']['decision'] for r in new[:count]]
    assert all(r['routing']['decision']==dec[i%count] for i,r in enumerate(new))
    screening = np.array([r['routing']['screen_ms'] for r in new]).reshape(repeats,count)
    early = {'vertical_profile','broken_rows','uneven_columns'}
    rejected = np.array([x in early for x in dec])
    rows = []
    for k in ROUTES:
        speed = np.median(med['base']) / np.median(med[k])
        diff = {i%count for i,(a,b) in enumerate(zip(old,data[k])) if mismatch(a,b)}
        rows.append([ROUTES[k],*[f'{v:.1f}' for v in np.percentile(med[k],[0,50,95,100])],
                     f'{speed:.2f}×',len(diff)])
    result = f'<h2>{title}</h2><p>{count} фото · {repeats} проходов на каждый вариант</p>'
    result += table('Алгоритм|Мин|Медиана|P95|Макс|Ускорение|Расхождения',rows)
    changes = {i%count for i,(a,b) in enumerate(zip(plain,new))
               if mismatch(a,b) or a['cells']!=b['cells'] or a['total']!=b['total']}
    shifts = [difference(a,b) for a,b in zip(old,new)]
    largest = max(x for x in shifts if x is not None)
    result += f'<p>Отличия от геометрии без отбора по сетке и итогу — {len(changes)} фото. Максимальное смещение точки контура ячейки относительно исходной версии при совпадении структуры — {largest:.2f} px.</p>'
    result += '<p>'+' · '.join(f'{DECISIONS[k]} — {n}' for k,n in Counter(dec).most_common())+'</p>'
    if rejected.any():
        subset = [round(float(np.median(med[k][rejected])),1) for k in ROUTES]
        result += f'<p>На {rejected.sum()} фото, отсеянных новой проверкой, медиана проверки составила {np.median(screening[:,rejected]):.2f} мс. Медиана полной обработки без отбора — {subset[1]} мс, с отбором — {subset[2]} мс.</p>'
        print('rejected',subset,'gate',np.median(screening[:,rejected]))
    print(tag,rows,Counter(dec),'changes',changes,'max shift',largest)
    trials = [[i+1,*[f'{np.median(timings[k][i]):.1f}' for k in ROUTES]] for i in range(repeats)]
    result += '<details><summary>Медианы по проходам</summary>'+table('Проход|Исходный|Без отбора|С отбором',trials)+'</details>'
    by_file = []
    for i in np.argsort(-med['screen']):
        f = Path(files[i])
        shift = shifts[i]
        by_file.append([i+1,f.parent.name if tag=='fullgate' else f.name,
                        *[f'{med[k][i]:.1f}' for k in ROUTES],DECISIONS[dec[i]],
                        new[i]['route'],new[i]['state'],len(new[i]['cells']),
                        '—' if shift is None else f'{shift:.2f}'])
    return result+'<details><summary>Все файлы по убыванию времени</summary>'+table(
        '№|Фото или папка|Исходный|Без отбора|С отбором|Решение|Маршрут|Статус|Ячеек|Сдвиг, px',by_file)+'</details>'


if __name__ == '__main__':
    html = """<!doctype html><html lang="ru"><meta charset="utf-8"><title>Grid Maker · отбор по линиям</title>
<style>body{font:16px system-ui;color:#18364e;margin:4%;background:#f3f6fa}
table{width:100%;border-collapse:collapse;background:white;white-space:nowrap}div{overflow:auto}
td,th{padding:10px;text-align:right;border-bottom:1px solid #dee5ef}td:first-child,th:first-child{text-align:left}
th{background:#184966;color:white}p{max-width:1000px;line-height:1.5}summary{cursor:pointer;padding:10px}
details{background:white;margin:6px 0}h2{margin-top:2em}</style>
<h1>Grid Maker · предварительный отбор чеков</h1>
<p>CPU, время в мс. От чтения файла до проверки итога, без OCR и загрузки моделей.
Варианты чередовались. Сначала взята медиана повторов каждого снимка, затем перцентили по файлам.
Оба быстрых варианта используют табличную нормализацию PicoDet и повторно используют результат детектора.</p>
<p>Расхождение — смена статуса сетки или итога, числа строк или столбцов хотя бы в одном проходе относительно исходной версии.
Пороги настраивались на этой подборке. Сходство с исходной версией не гарантирует точность по эталону.</p>"""
    html += section('gate','Последние фотографии WhatsApp')
    html += section('fullgate','Основная подборка')
    (ROOT/'reports'/'fast_grid.html').write_text(html+'</html>',encoding='utf8')
