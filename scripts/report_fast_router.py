"""Build a self-contained visual report from the measured speed-first experiment."""
import base64
import collections
import html
import json
import os
import statistics
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
TEMP = Path(os.environ['TEMP']) / 'grid_speed_first_router'
DATA = ROOT / 'reports/быстрый_роутер_данные.json'
OUT = ROOT / 'reports/быстрый_роутер_скорость_и_отказы.html'
d = json.loads(DATA.read_text(encoding='utf8'))
all_items = d['images']; photos = [x for x in all_items if x['index'] != 37]
assert len(all_items) == 54 and len(photos) == 53
esc = lambda x: html.escape(str(x))
fmt = lambda x: '—' if x is None else f'{x:.1f}'
labels = {'grid_hits_roi_edge':'Сетка слишком близко к краю ROI', 'boundary_count':'Неверное число границ',
          'audit_not_all_grid_lines_optically_verified':'Аудит не подтвердил все линии',
          'fit_INSUFFICIENT_SUPPORT':'Недостаточно опорных линий', 'table_not_found':'PicoDet не нашёл область',
          'audit_suspicious_partial_unmatched_line':'Аудит: подозрительная частичная линия',
          'audit_pass':'Прошли формальные проверки'}
times = [x['experiment']['timings_ms']['total'] for x in photos]
passed = [x for x in photos if x['experiment']['decision'] == 'candidate_passed_checks']
reasons = collections.Counter(x['experiment']['reason'] for x in photos if x not in passed)
rows = ''.join(f'<tr><td>{esc(labels.get(k,k))}<br><code>{esc(k)}</code></td><td>{v}</td><td>{", ".join(str(x["index"]) for x in photos if x["experiment"]["reason"]==k)}</td></tr>' for k,v in reasons.most_common())
notes = {2:'Нет достаточной опоры у fit_grid. Возвращён отказ.',
         4:'Ранее вторая попытка с большим запасом прошла проверку; здесь она исключена ради скорости.',
         16:'Здесь сетка слишком близка к краю ROI; в предыдущем эксперименте повтор с расширением прошёл.',
         21:'Длинный чек: PicoDet не нашёл область на полном кадре. В этом эксперименте фрагменты не запускались.',
         23:'Проверки пройдены, но ориентация чека повёрнута на 90°, строки и столбцы интерпретируются неверно. Это известное ошибочное принятие.',
         31:'Ранее повтор с увеличенным ROI прошёл проверку; здесь возвращён отказ.',
         43:'Быстрая сетка отклонена; ранее резерв тоже дал только два интервала при более 20 строках.',
         45:'Повёрнутый длинный чек: неверное количество границ; отказ. Ориентация не исправлялась.',
         49:'Ранее повтор с увеличенным ROI прошёл проверку; здесь возвращён отказ.',
         37:'Пустой контроль, исключён из статистики: область не найдена, отказ.'}

def card(x):
    i=x['index']; p=x['experiment']; t=p['timings_ms']; fit=p.get('fit') or {}; prev=x['previous']
    image=base64.b64encode((TEMP/f'{i}.jpg').read_bytes()).decode('ascii')
    note=f'<p class="warn">{esc(notes[i])}</p>' if i in notes else ''
    status='Кандидат прошёл проверки — качество не подтверждено' if p['decision']=='candidate_passed_checks' else 'Нет уверенного результата'
    return f'''<article><h3>№{i}: {esc(status)}</h3>{note}<div class="case"><div><img loading="lazy" src="data:image/jpeg;base64,{image}" alt="Чек {i}: результат единственной попытки"><p><span class="orange">■</span> PicoDet_layout_1x_table: область модели с запасом 10 px. <span class="blue">■</span> AutoGrid GridRefine V3 / fit_grid: рассчитанные линии. Их отсутствие или отклонение — часть результата; цвета могут перекрываться.</p></div><div><p><b>Выбранный маршрут:</b> {esc(p['route'])}; <b>причина:</b> {esc(labels.get(p['reason'],p['reason']))} ({esc(p['reason'])}).</p><p><b>Время:</b> всего {fmt(t.get('total'))} мс; PicoDet {fmt(t.get('picodet'))} мс; fit_grid {fmt(t.get('fit'))} мс; проверка {fmt(t.get('gate'))} мс; чтение отдельно {fmt(x['read_ms'])} мс. Загрузка модели отдельно.</p><p><b>Линии:</b> {esc(fit.get('horizontal_boundaries','—'))} горизонтальных / {esc(fit.get('vertical_boundaries','—'))} вертикальных. ROI: {esc(p.get('roi','—'))}.</p><p><b>Предыдущий замер:</b> исходный путь {fmt(prev['baseline']['ms'])} мс; каскад с повторами {fmt(prev['proposed']['timings_ms']['total_ms'])} мс. Замеры сделаны в разные запуски; только ориентировочное сравнение.</p><details><summary>Все данные измерения и проверки</summary><pre>{esc(json.dumps(p,ensure_ascii=False,indent=2))}</pre></details></div></div></article>'''

priority=[23,43,45,21,2,16,4,31,49]
ordered=[next(x for x in photos if x['index']==i) for i in priority]
ordered += [x for x in photos if x['index'] not in priority and x not in passed]
ordered += [x for x in photos if x['index'] not in priority and x in passed]
doc=f'''<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Быстрый путь: скорость и отказы</title><style>body{{font:16px/1.5 system-ui;background:#f4f6f9;color:#182334;margin:0}}main{{max-width:1400px;margin:auto;padding:24px}}article,section{{background:#fff;border:1px solid #d9e0e9;border-radius:10px;padding:18px;margin:16px 0}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #d9e0e9;padding:8px;text-align:left;vertical-align:top}}.case{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}img{{max-width:100%;max-height:1100px}}.blue{{color:#0078ff}}.orange{{color:#ef9100}}.warn{{background:#fff0d2;padding:10px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}}@media(max-width:760px){{.case{{grid-template-columns:1fr}}}}</style></head><body><main>
<h1>Скоростной эксперимент: один выбранный путь</h1><section><h2>Результат</h2><p><b>Медиана {statistics.median(times):.1f} мс, P90 {np.percentile(times,90):.1f} мс, максимум {max(times):.1f} мс.</b> Быстрые формальные проверки пройдены на {len(passed)} из 53 файлов; на {53-len(passed)} возвращён отказ. На №23 проверка ошибочно приняла сетку повёрнутого чека, поэтому эти 15 — не подтверждённые правильные результаты и не процент надёжности.</p>
<table><tr><th>Путь</th><th>Медиана</th><th>P90</th><th>Результат</th></tr><tr><td>Предыдущий исходный геометрический</td><td>300,4 мс</td><td>1917,8 мс</td><td>52 возврата сетки, 1 ошибка; правильность не подтверждена</td></tr><tr><td>Предыдущий каскад с повторами и резервом</td><td>421,0 мс</td><td>1861,3 мс</td><td>19 кандидатов, 34 возврата резерва; правильность не подтверждена</td></tr><tr><td>Текущий эксперимент — одна попытка, отказ при сомнении</td><td>{statistics.median(times):.1f} мс</td><td>{np.percentile(times,90):.1f} мс</td><td>{len(passed)} прошли проверки, {53-len(passed)} отказов</td></tr></table><p>Сравнение времени приблизительное: прогоны выполнялись в разное время, по одному разу, под возможной разной нагрузкой. Быстрое завершение часто означает отказ, а не ускоренное решение той же задачи. Предыдущий путь также мог вернуть неверную сетку.</p>
<p><b>Вывод:</b> этот вариант нельзя считать готовой заменой: слишком много отказов и есть известное ошибочное принятие ориентации. Семнадцать отказов связаны с близостью сетки к краю ROI; это направление для исследования ложных отказов, а не доказательство, что защиту безопасно отключить. Обещания 80% успеха и P90 ниже 300 мс при сохранении качества пока не подтверждены.</p></section>
<section><h2>Что именно измерено</h2><p>53 файла и отдельно пустой контроль №37; №21 и №33 — один снимок в разных кодировках. Один прогон на файл; прогрев только на синтетическом пустом изображении; CPU, четыре потока, Python 3.14. Время включает один вызов PicoDet, не более одной подгонки и аудита; чтение файла и загрузка модели исключены, OCR не применяется. Каждому этапу назначен отдельный таймер.</p><p>При отсутствии единственного бокса — отказ. Иначе ROI с запасом 10 px, fit_grid, геометрические проверки и аудит напечатанных линий. Повторов, трёх фрагментов, исправления ориентации и тяжёлого резерва здесь нет. Это только эксперимент speed-first, а не полноценный профайлер/router со всеми маршрутами со скриншотов. Локальная копия логики проекта №18 использована изолированно; исходный проект №18 не изменён. Независимой разметки нет, качество и ложные отказы количественно не измерены.</p></section>
<section><h2>Причины отказа</h2><table><tr><th>Причина</th><th>Файлов</th><th>Номера</th></tr>{rows}</table></section><h2>Сначала спорные случаи и отказы</h2>{''.join(card(x) for x in ordered)}<h2>Пустой контроль</h2>{card(next(x for x in all_items if x['index']==37))}</main></body></html>'''
OUT.write_text(doc,encoding='utf8')
print(OUT, OUT.stat().st_size, 'photos',len(photos),'passed',len(passed),'median',statistics.median(times))
