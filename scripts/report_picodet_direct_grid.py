"""Build the self-contained report from existing measurements; never runs a detector."""
import base64
import collections
import html
import json
import os
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TEMP = Path(os.environ['TEMP']) / 'grid_picodet_direct_once'
DATA = ROOT / 'reports/однопроходный_эксперимент_сетки_данные.json'
OUT = ROOT / 'reports/сравнение_сетки_один_прогон.html'
d = json.loads(DATA.read_text(encoding='utf-8'))
items = d['images']
photos = [x for x in items if x['index'] != 37]
assert len(items) == 54 and len(photos) == 53 and len({x['index'] for x in items}) == 54

esc = lambda x: html.escape(str(x))
fmt = lambda x: '—' if x is None else f'{x:.1f}'
reason_names = {
    'boundary_count': 'Число границ: меньше 3 горизонтальных или не ровно 5 вертикальных',
    'audit_not_all_grid_lines_optically_verified': 'Аудит не подтвердил все построенные горизонтальные линии',
    'fit_INSUFFICIENT_SUPPORT': 'Недостаточно опорных линий для построения',
    'audit_suspicious_partial_unmatched_line': 'Аудит нашёл подозрительную частичную линию',
    'grid_hits_roi_edge': 'Построенная сетка слишком близко к краю ROI',
    'table_not_found': 'Область таблицы не найдена', 'audit_pass': 'Проверки быстрого пути пройдены',
}
special = {
    2: 'Тонкие линии: быстрая подгонка не нашла достаточную опору. Резерв вернул 4 интервала; это не проверка их качества.',
    21: 'Длинный чек: целиком PicoDet область не нашёл; три фрагмента позволили получить ROI. У быстрой попытки лишняя вертикальная линия, резерв вернул 31 интервал. Файл №33 — тот же снимок в другой кодировке.',
    23: 'Поворот на 90°: проверка приняла сетку, но направления строк и столбцов перепутаны: 4 интервала вычислены поперёк товарных строк. Итог также вне сетки. Для дальнейшего распознавания нужна проверка ориентации.',
    43: 'На быстрой попытке видно много товарных строк, но верхняя часть таблицы пропущена и число вертикальных границ неверно; попытка отклонена. Оба итоговых пути вернули лишь 2 интервала при более чем 20 строках — явный недосчёт.',
    45: 'Поворот на 90°: быстрая попытка отклонена по числу границ. Резерв затратил около 6 секунд и вернул 9 интервалов поперёк изображения; это не соответствует структуре примерно 17 строк на чеке.',
    37: 'Пустой контроль: таблица не найдена; резерв также завершился отказом.',
}
reasons = collections.Counter(x['proposed']['attempts'][-1]['reason'] for x in photos if x['proposed']['result']['status'] != 'fast_candidate')
fast = [x for x in photos if x['proposed']['result']['status'] == 'fast_candidate']
base_times = [x['baseline']['ms'] for x in photos]
new_times = [x['proposed']['timings_ms']['total_ms'] for x in photos]

def metric(v):
    return f'{statistics.median(v):.1f} / {np.percentile(v, 90):.1f} / {max(v):.1f}'

def attempt(a, n):
    aud = a.get('audit') or {}
    detail = ''
    if aud:
        detail = (f"; подтверждено линий {aud.get('strong_line_count', '—')} из {aud.get('expected_grid_lines', '—')}; "
                  f"неподтверждённые индексы {aud.get('unverified_grid_edges', [])}; "
                  f"подозрительные частичные {aud.get('suspicious_partial_rows', [])}")
    return (f"Попытка {n}: запас {a.get('pad_px', '—')} px; ROI {esc(a.get('roi', '—'))}; "
            f"горизонтальных/вертикальных {a.get('h', '—')}/{a.get('v', '—')}; "
            f"построение {fmt(a.get('fit_ms'))} мс, проверка {fmt(a.get('gate_ms'))} мс; "
            f"{esc(reason_names.get(a['reason'], a['reason']))} ({esc(a['reason'])}){esc(detail)}")

def card(x):
    i = x['index']; b = x['baseline']; p = x['proposed']; r = p['result']; ts = p['timings_ms']
    accepted = r['status'] == 'fast_candidate'
    status = 'Быстрый кандидат принят проверками' if accepted else ('Резерв вернул сетку' if r['status'] == 'fallback_returned' else 'Уверенная сетка не получена')
    img = TEMP / f'{i}_fast_attempt.jpg'
    data = base64.b64encode(img.read_bytes()).decode('ascii')
    ats = ''.join(f'<li>{attempt(a, j)}</li>' for j, a in enumerate(p['attempts'], 1))
    tiles = ', '.join(fmt(v) for v in p['tile_calls_ms']) or 'не запускались'
    score = ', '.join(fmt(z['score']) for z in p['boxes']) or 'не найдено'
    note = f"<p class='warning'><strong>Осмотр:</strong> {esc(special[i])}</p>" if i in special else ''
    visuals = []
    for label, present, method, caption in [
        ('baseline', x['images']['baseline'], b.get('method'), 'Исходный геометрический путь'),
        ('final', x['images']['final'] and not accepted, (r.get('fallback') or {}).get('method'), 'Итог нового каскада: резервный геометрический путь'),
    ]:
        if present:
            encoded = base64.b64encode((TEMP / f'{i}_{label}.jpg').read_bytes()).decode('ascii')
            visuals.append(f'<div><h4>{esc(caption)}</h4><img loading="lazy" src="data:image/jpeg;base64,{encoded}" alt="{esc(caption)}: чек {i}"><p class="legend"><span class="blue">■</span> {esc(method or "build_grid")}: возвращённые линии сетки. Показана преобразованная область; координаты отличаются от исходного фото.</p></div>')
    extra = '<div class="case">' + ''.join(visuals) + '</div>' if visuals else ''
    return f'''<article id="case{i}"><h3>№{i} · {esc(status)}</h3>{note}
<div class="case"><div><img loading="lazy" src="data:image/jpeg;base64,{data}" alt="Чек {i}, последняя быстрая попытка">
<p class="legend"><span class="orange">■</span> PicoDet_layout_1x_table + запас: граница ROI последней попытки. <span class="blue">■</span> AutoGrid GridRefine V3 / fit_grid: линии последней быстрой попытки. Линии могут отсутствовать; если попытка отклонена, они не являются итоговой сеткой. При совпадении линий один цвет может перекрывать другой.</p></div>
<div><p><b>Итог:</b> {esc(status)}; интервалов {esc(r.get('rows', '—'))}, горизонтальных/вертикальных линий {esc(r.get('h', '—'))}/{esc(r.get('v', '—'))}. Резерв: {esc((r.get('fallback') or {}).get('method') or 'не использован / нет результата')}.</p>
<p><b>Время:</b> новый каскад {fmt(ts['total_ms'])} мс; PicoDet {fmt(ts.get('picodet_ms'))} мс; фрагменты всего {fmt(ts.get('tile_total_ms'))} мс (по отдельности: {tiles}); резерв {fmt(ts.get('fallback_ms'))} мс. Время отдельных попыток ниже.</p>
<p><b>Исходный путь:</b> {esc(b['status'])}, {esc(b.get('method') or 'нет результата')}, {esc(b.get('rows', '—'))} интервалов, {fmt(b['ms'])} мс. Чтение изображения отдельно: {fmt(x['read_ms'])} мс. Оценка PicoDet: {score}.</p><ul>{ats}</ul>
<details><summary>Полные записанные данные этого случая</summary><pre>{esc(json.dumps(x, ensure_ascii=False, indent=2))}</pre></details></div></div>{extra}</article>'''

reason_rows = ''.join(f'<tr><td>{esc(reason_names.get(k,k))}<br><code>{esc(k)}</code></td><td>{v}</td><td>{", ".join(str(x["index"]) for x in photos if x["proposed"]["result"]["status"] != "fast_candidate" and x["proposed"]["attempts"][-1]["reason"] == k)}</td></tr>' for k,v in reasons.most_common())
priority = [23, 43, 45, 21, 2]
ordered = [next(x for x in photos if x['index'] == i) for i in priority]
ordered += [x for x in photos if x['index'] not in priority and x['proposed']['result']['status'] != 'fast_candidate']
ordered += [x for x in photos if x['index'] not in priority and x['proposed']['result']['status'] == 'fast_candidate']
cards = ''.join(card(x) for x in ordered)
blank = card(next(x for x in items if x['index'] == 37))
doc = f'''<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Сетка: один прогон на фотографию</title><style>
body{{font:16px/1.5 system-ui,sans-serif;color:#182334;background:#f4f6f9;margin:0}} main{{max-width:1400px;margin:auto;padding:28px}} h1,h2,h3{{line-height:1.2}} article,.panel{{background:#fff;border:1px solid #d9e0e9;border-radius:10px;padding:18px;margin:16px 0}} table{{border-collapse:collapse;width:100%;background:white}}td,th{{padding:8px;border:1px solid #d9e0e9;text-align:left;vertical-align:top}}.case{{display:grid;grid-template-columns:minmax(280px,1fr) minmax(300px,1fr);gap:18px}}img{{max-width:100%;max-height:1100px;object-fit:contain}}.legend{{font-size:.9em}}.orange{{color:#ef9100}}.blue{{color:#0078ff}}.warning{{background:#fff0d2;padding:10px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}}code{{font-size:.85em}} @media(max-width:760px){{.case{{grid-template-columns:1fr}}main{{padding:12px}}}}
</style></head><body><main><h1>Построение сетки: один прогон на каждом фото</h1>
<section class="panel"><h2>Главное</h2><p><b>Ускорение всего набора не подтвердилось:</b> медиана выросла с {statistics.median(base_times):.1f} до {statistics.median(new_times):.1f} мс. Быстрый путь прошёл внутренние проверки на {len(fast)} из 53 файлов; на остальных 34 вызван резерв. Возврат сетки и прохождение эвристик не доказывают правильность.</p>
<table><tr><th>Путь</th><th>Медиана / P90 / максимум, мс на файл</th><th>Что вернул</th></tr><tr><td>Исходный геометрический</td><td>{metric(base_times)}</td><td>52 возврата сетки, 1 ошибка</td></tr><tr><td>PicoDet → fit_grid → проверка → резерв</td><td>{metric(new_times)}</td><td>19 быстрых кандидатов, 34 возврата резерва</td></tr></table>
<p>№23 формально принят с перепутанной ориентацией. На №43 оба пути вернули только 2 интервала при более 20 строках. На №45 новый путь занял 6,2 с, и ориентация не обработана корректно. Поэтому ни 53 возврата, ни 19 прошедших проверку нельзя считать процентом надёжности.</p>
<p>Из 19 быстрых кандидатов у 18 доступно сравнение с исходным путём: число интервалов совпало во всех 18. Это диагностика, а не проверка расположения линий, полноты товарных строк или сохранности итога. На некоторых снимках итог находится вне сетки. Успешность по эталону определить нельзя: независимой разметки правильных границ и строк нет.</p>
<p><b>Рекомендация:</b> не внедрять этот каскад как готовое решение. В первую очередь проверить ориентацию до интерпретации сетки и доработать проверку полноты на длинных чеках; отдельно исследовать, где проверка числа вертикальных линий отклоняет полезную сетку. Ослаблять защиту без проверки пропусков строк нельзя.</p></section>
<section class="panel"><h2>Причины перехода на резерв</h2><p>Показана причина последней быстрой попытки: первая попытка могла иметь другую причину. «Отказ» означает отказ быстрой проверки, а не доказанную ошибку сетки. Все причины и измерения каждой попытки приведены ниже.</p><table><tr><th>Причина</th><th>Файлов</th><th>Номера</th></tr>{reason_rows}</table></section>
<section class="panel"><h2>Методика и ограничения</h2><p>53 файла фотографий и отдельный пустой контроль №37. №21 и №33 — один снимок в разных кодировках, поэтому файлы не равны независимым чекам. Каждый из двух путей вызван один раз на каждый файл, последовательно: сначала исходный, затем новый. Повторная попытка и три фрагмента — внутренние этапы нового пути и включены в его время. Прогрев — только на синтетическом пустом изображении. Один прогон чувствителен к нагрузке и порядку выполнения.</p>
<p>CPU, Python 3.14, четыре потока; загрузка модели {fmt(d['setup']['picodet_load_ms'])} мс и чтение файлов отдельно, OCR отсутствует. P90 вычислен numpy.percentile. Новый путь: PicoDet с порогом 0,5, ROI с запасом 10 px, fit_grid, проверки формы, отступов и аудита напечатанных линий внутри ROI; одна повторная попытка с увеличенным ROI; если таблица не найдена — три перекрывающихся фрагмента; затем резерв build_grid. Условия согласования фрагментов строгие. При касании бумажной маской края кадра сам по себе отказ не применяется.</p>
<p>Для эксперимента использована локальная копия логики проекта №18 в App/: fit_grid, аудит и существующий геометрический путь. Сам проект №18 не изменён. Это изолированный эксперимент, а не интеграция в основное приложение. Для каждого файла отдельно показана последняя быстрая попытка, а где доступно — результат исходного и резервного путей.</p></section>
<h2>Сначала спорные случаи и отказы быстрой проверки</h2>{cards}<h2>Пустой контроль, вне статистики 53 фото</h2>{blank}
</main></body></html>'''
OUT.write_text(doc, encoding='utf-8')
print(f'{OUT}: {OUT.stat().st_size} bytes; photos={len(photos)}, fast={len(fast)}, fallback={sum(reasons.values())}')
