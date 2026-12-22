"""Self-contained report for the frame-aware grid experiment."""
import base64
import collections
import html
import json
import os
import statistics
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
TEMP=Path(os.environ['TEMP'])/'grid_frame_aware_once'
OUT=ROOT/'reports/сетка_край_кадра_и_300мс.html'
d=json.loads((ROOT/'reports/учет_края_кадра_данные.json').read_text(encoding='utf8'))
a=[x for x in d['images'] if x['index']!=37]
assert len(a)==53 and len(d['images'])==54
esc=lambda x:html.escape(str(x))
fmt=lambda x:'—' if x is None else f'{x:.1f}'
times=[x['experiment']['timings_ms']['total'] for x in a]
passed=[x for x in a if x['experiment']['decision']=='candidate_passed_checks']
reasons=collections.Counter(x['experiment']['reason'] for x in a if x['experiment']['decision']!='candidate_passed_checks')
labels={'boundary_count':'Число границ отличается от ожидаемого','audit_not_all_grid_lines_optically_verified':'Аудит не подтвердил все линии','fit_INSUFFICIENT_SUPPORT':'Недостаточно видимых опорных линий','audit_suspicious_partial_unmatched_line':'Подозрительная частичная линия','table_not_found':'PicoDet не нашёл таблицу','grid_hits_internal_roi_edge':'Сетка у внутреннего края ROI','audit_pass':'Формальные проверки пройдены'}
notes={2:'Тонкие линии: недостаточно опоры для построения.',8:'На меньшем запасе 10 px проверки были пройдены; увеличение запаса добавило лишние линии.',10:'ROI достигает левого края кадра: отказ связан с числом границ, не с самим касанием кадра.',16:'На запасе 10 px предыдущая попытка упиралась во внутренний край ROI; здесь проверка пройдена.',17:'ROI достигает правого края кадра; отказ относится к другому, внутреннему краю ROI.',21:'Длинный чек: детектор полного кадра таблицу не нашёл; фрагменты здесь не запускались.',23:'Известная ошибка: чек повёрнут, но проверка приняла перепутанные направления строк и столбцов.',32:'ROI достигает нижнего края кадра. Причина отказа — число найденных границ, а не касание кадра.',43:'Быстрая сетка отклонена; ранее резервный метод вернул только два интервала при более чем 20 строках.',45:'Поворот на 90°: число границ неверное; отдельное исправление ориентации не выполнялось.',37:'Пустой контроль, исключён из статистики.'}

def card(x):
 i=x['index'];p=x['experiment'];q=x['previous'];t=p['timings_ms'];f=p.get('fit') or {}
 image=base64.b64encode((TEMP/f'{i}.jpg').read_bytes()).decode('ascii')
 state='Кандидат прошёл проверки' if p['decision']=='candidate_passed_checks' else 'Нет уверенного результата'
 note=f'<p class="warn">{esc(notes[i])}</p>' if i in notes else ''
 return f'''<article><h3>№{i} — {esc(state)}</h3>{note}<div class="case"><div><img loading="lazy" src="data:image/jpeg;base64,{image}" alt="Фото {i} и результат"><p><span class="orange">■</span> PicoDet_layout_1x_table с запасом: область поиска ROI. <span class="blue">■</span> AutoGrid GridRefine V3 / fit_grid: построенные линии. Это последняя и единственная попытка; линии не подтверждают качество. Цвета могут перекрываться.</p></div><div><p><b>Результат:</b> {esc(state)}; причина {esc(labels.get(p['reason'],p['reason']))} ({esc(p['reason'])}). На предыдущем запасе 10 px: {esc(q['decision'])}, {esc(q['reason'])}.</p><p><b>Время:</b> всего {fmt(t.get('total'))} мс; PicoDet {fmt(t.get('picodet'))} мс; построение {fmt(t.get('fit'))} мс; проверка {fmt(t.get('gate'))} мс; чтение отдельно {fmt(x['read_ms'])} мс. Загрузка модели и вывод результатов не включены.</p><p><b>ROI:</b> {esc(p.get('roi','—'))}; запас {esc(p.get('pad_px','—'))} px; касание кадра ROI: {esc(p.get('roi_touches_frame','—'))}; линии: {esc(f.get('horizontal_boundaries','—'))} горизонтальных, {esc(f.get('vertical_boundaries','—'))} вертикальных.</p><details><summary>Полная диагностика</summary><pre>{esc(json.dumps(p,ensure_ascii=False,indent=2))}</pre></details></div></div></article>'''

rows=''.join(f'<tr><td>{esc(labels.get(k,k))}<br><code>{esc(k)}</code></td><td>{v}</td><td>{", ".join(str(x["index"]) for x in a if x["experiment"]["reason"]==k)}</td></tr>' for k,v in reasons.most_common())
priority=[23,43,45,21,10,17,32,2,16,8]
ordered=[next(x for x in a if x['index']==i) for i in priority]
ordered += [x for x in a if x['index'] not in priority and x['experiment']['decision']!='candidate_passed_checks']
ordered += [x for x in a if x['index'] not in priority and x['experiment']['decision']=='candidate_passed_checks']
readmax=max(x['read_ms']+x['experiment']['timings_ms']['total'] for x in a)
doc=f'''<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Товарная сетка и край кадра</title><style>body{{font:16px/1.5 system-ui;background:#f4f6f9;color:#182334;margin:0}}main{{max-width:1400px;margin:auto;padding:24px}}article,section{{background:#fff;border:1px solid #d9e0e9;border-radius:10px;padding:18px;margin:16px 0}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #d9e0e9;padding:8px;text-align:left;vertical-align:top}}.case{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}img{{max-width:100%;max-height:1100px}}.blue{{color:#0078ff}}.orange{{color:#ef9100}}.warn{{background:#fff0d2;padding:10px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}}@media(max-width:760px){{.case{{grid-template-columns:1fr}}}}</style></head><body><main><h1>Товарная сетка: запас ROI и край кадра</h1>
<section><h2>Вывод</h2><p>В одном прогоне медиана обработки составила <b>{statistics.median(times):.1f} мс</b>, P90 {np.percentile(times,90):.1f} мс, максимум {max(times):.1f} мс на 53 файлах. Вместе с отдельно измеренным чтением максимальная сумма составила {readmax:.1f} мс. Загрузка модели и передача результата не включены; жёсткий тайм-аут не реализован. Один прогон не доказывает ограничение 300 мс для всех будущих чеков.</p><p>Формальные проверки пройдены на <b>{len(passed)} из 53</b>, остальные {53-len(passed)} получили отказ. На №23 проверка ошибочно приняла сетку повёрнутого чека. Независимой разметки нет; считать эти 15 правильными результатами и вычислять процент качества нельзя. Требования к качеству и покрытию пока не выполнены.</p><p>Увеличение первоначального запаса относительно 10 px позволило пройти проверку на №4, 16, 31, 49, но привело к отказу на ранее прошедших №8, 11, 34, 36. Это показывает, что один фиксированный больший запас не решает проблему.</p></section>
<section><h2>Край фотографии</h2><p>Касание края кадра само по себе не является причиной отказа. Проверка близости к краю ROI действует только там, где за этим краем есть дополнительные пиксели исходного кадра. ROI дошёл до левого края у №10, правого у №17 и нижнего у №32. Во всех трёх случаях отказ вызван другой проверкой. Касание ROI и физическое обрезание товара кадром — разные события; полнота невидимой области не проверена.</p></section>
<section><h2>Методика</h2><p>На каждом из 53 файлов и пустом контроле №37 по одному запуску: PicoDet с порогом 0,5; ROI с запасом 4% ширины бокса, минимум 26 px; fit_grid; проверка формы и аудит печатных линий внутри ROI. При сомнении — отказ. Трёх фрагментов для длинного чека, обработки ориентации и резерва нет. Прогрев только на синтетическом изображении. CPU, Python 3.14, четыре потока, OCR не используется. №21 и №33 — один снимок в разных кодировках. Сравнение с предыдущим прогоном при других условиях ориентировочно.</p><p>Использована локальная копия геометрии проекта №18, исходный проект не изменён. Эксперимент не интегрирован в основное приложение.</p></section><section><h2>Причины отказов</h2><table><tr><th>Причина</th><th>Файлов</th><th>Номера</th></tr>{rows}</table></section><h2>Спорные случаи и отказы</h2>{''.join(card(x) for x in ordered)}<h2>Пустой контроль</h2>{card(next(x for x in d['images'] if x['index']==37))}</main></body></html>'''
OUT.write_text(doc,encoding='utf8')
print(OUT,OUT.stat().st_size,'images',len(d['images']),'passed',len(passed))
