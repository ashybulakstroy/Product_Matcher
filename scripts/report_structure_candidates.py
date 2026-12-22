"""Build an autonomous visual comparison from measured and prior candidate data."""
import base64,html,json,os,statistics
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parent.parent;TEMP=Path(os.environ['TEMP'])/'grid_structure_screen'
OUT=ROOT/'reports/сравнение_моделей_построения_сетки.html'
d=json.loads((ROOT/'reports/модели_структуры_данные.json').read_text(encoding='utf8'))
esc=lambda x:html.escape(str(x))
order=['Table Transformer v1.1 INT8','SLANet-plus','UNet CPU 4','UNet','SLANet-ZH','SLANet-EN','Cycle-CenterNet']
diagnoses={
 'Table Transformer v1.1 INT8':('Строки и столбцы охватывают область на части коротких чеков; точность контуров не подтверждена.','№2: граница между товарами не выделена надёжно; №32 и №43: ряд границ пересекает текст.','№10/17: боковой обрез учитывается приблизительно; №32: обнаружен лишний столбец; №23/45: ориентация перепутана.'),
 'SLANet-plus':('Быстрый, но отдельные рамки ячеек часто проходят внутри поля, а не по его печатной границе.','№10 и №32: границы строк и рамки многочисленных ячеек не совпадают с печатью.','№10: левый обрез не восстанавливается; №43: в логической структуре 6 столбцов; №45: перепутаны направления.'),
 'UNet CPU 4':('На ряде вертикальных снимков контуры визуально ближе к печатным, но полного покрытия не доказано.','№2 и №10: нижняя часть/итог требуют проверки; №43: мелкие строки могут слипаться.','№17: видимый край столбца приближён; №23/45: логическая ориентация не исправлена.'),
 'UNet':('На вертикальных чеках выглядит перспективнее SLANet, но скорость на текущей выборке выше 300 мс.','№32/43: многие строки видны, точность каждой не подтверждена; в старом прогоне №21 получены ячейки.','№10/17: крайние поля обрезаны; индексы логической структуры могут содержать лишние столбцы.'),
 'SLANet-ZH':('На некоторых коротких чеках есть покрытие основных полей; на наклонённых и длинных рамки заметно уходят от границ.','№2 и №32: рамки отдельных ячеек не совпадают с печатью.','№43: в логической структуре 5 столбцов; №45: ориентация перепутана.'),
 'SLANet-EN':('На нескольких фото рамки расположены преимущественно вокруг текста, а не по полным ячейкам.','№2 и №32: много лишних рамок и строк.','№16/17/32: в структуре всего 3 столбца; №45: ориентация не обработана.'),
 'Cycle-CenterNet':('На вертикальных чеках отдельные границы визуально близки к ячейкам; полного покрытия не доказано.','№2: логическая структура содержит лишние строки.','№32 и №45: логическая структура имеет лишние столбцы; требует существенно больше времени.')}

def summary(name):
 arr=[(x['pico_ms'],x['results'][name]['ms']) for x in d['images'] if x['results'].get(name,{}).get('status')=='returned']
 if not arr:return '—','—','—'
 v=[a+b for a,b in arr];return f'{statistics.median(v):.1f}',f'{np.percentile(v,90):.1f}',f'{max(v):.1f}'
rows=''
for name in order:
 a,b,c=diagnoses[name];med,p90,mx=summary(name)
 rows+=f'<tr><td>{esc(name)}</td><td>{esc(a)}</td><td>{esc(b)}</td><td>{esc(c)}</td><td>{med} / {p90} / {mx}</td></tr>'
rows+='''<tr><td>RT-DETR-L wired, старый прогон</td><td>В старых результатах некоторые ячейки видны, встречаются лишние большие рамки вне таблицы.</td><td>Полнота строк не размечена.</td><td>Полнота и лишние столбцы не размечены.</td><td>≈285 мс только модель; 9 старых запусков, включая ручной ROI</td></tr><tr><td>AutoGrid GridRefine V3, старый эксперимент</td><td>Быстро, но на №10/17 кривые пересекают текст.</td><td>На №43 пропущена часть таблицы.</td><td>На №10/17 внешние границы не найдены; поворот №23 интерпретирован неверно.</td><td>≈105 мс медиана PicoDet + fit + проверка на 53 файлах</td></tr><tr><td>SLANeXt wired ONNX — источник изучен</td><td colspan="3">Модель опубликована, ONNX вес ≈368 МБ. В этой среде запуск не проводился, качество и совместимость не подтверждены.</td><td>Не измерено</td></tr>'''

def dim(r):
 if r.get('rows') is not None:return f"объектов-строк {r['rows']}, объектов-столбцов {r['columns']}"
 logic=r.get('logic')
 if logic:
  try:return f"ячеек {r.get('cell_count')}; логический размер {max(int(z[1]) for z in logic)+1}×{max(int(z[3]) for z in logic)+1}"
  except (TypeError,ValueError,IndexError):pass
 return f"ячеек {r.get('cell_count','—')}; логика отсутствует"

notes={0:'Короткий чек: некоторые модели охватывают таблицу, но рамки ячеек и итог требуют проверки по печатным линиям.',
2:'Слабые линии: Table Transformer не разделил надёжно обе товарные позиции; SLANet-EN создаёт много лишних рамок.',
10:'Левый край товарной таблицы за кадром. Ни одна модель не восстанавливает отсутствующее содержимое; SLANet ошибается с геометрией.',
16:'Несколько строк: модели строят разные количества ячеек и логических столбцов; количество само по себе не подтверждает правильность.',
17:'Правый край таблицы обрезан. Линия на границе кадра может быть только виртуальной границей видимой части.',
21:'На новом прогоне PicoDet не нашёл ROI; структура не запускалась. Ниже отдельно показан сохранённый старый UNet на полном фото: метод вернул 124 ячейки за ≈216 мс, без оценки качества каждой ячейки.',
23:'Поворот на 90°: часть моделей строит визуальные области, но логическая интерпретация строк и столбцов неверна.',
32:'Длинная таблица: видны лишние/ошибочные границы. Отдельно нужно проверить все строки и крайние поля.',
43:'Длинная таблица: имеются ошибочные строки/ячейки; число найденных объектов не равно полноте.',
45:'Поворот на 90° и длинная таблица: отдельная коррекция ориентации отсутствует.'}

cards=[]
for x in d['images']:
 i=x['index'];figs=[]
 for name in order:
  m=d['models'][name];r=x['results'].get(name,{});p=TEMP/f'{i}_{m["kind"]}_{m["file"]}.jpg'
  if r.get('status')!='returned' or not p.exists():continue
  img=base64.b64encode(p.read_bytes()).decode('ascii')
  if m['kind']=='tatr':legend=f'<span class="orange">■</span> PicoDet: ROI с запасом. <span class="blue">■</span> {esc(name)}: предполагаемые столбцы. <span class="green">■</span> {esc(name)}: предполагаемые строки.'
  else:legend=f'<span class="orange">■</span> PicoDet: ROI с запасом. <span class="purple">■</span> {esc(name)}: рамки предсказанных ячеек.'
  figs.append(f'''<div><h4>{esc(name)}</h4><img loading="lazy" src="data:image/jpeg;base64,{img}" alt="Чек {i}: {esc(name)}"><p>{legend} Цвета могут перекрываться; это прогноз, не эталон.</p><p>{esc(dim(r))}. Модель {r['ms']:.1f} мс + PicoDet {x['pico_ms']:.1f} мс = {r['ms']+x['pico_ms']:.1f} мс; без чтения файла, коррекции ориентации и проверки результата.</p></div>''')
 if i==21:
  p=ROOT/'reports/exploratory/unet_7d0594169edb.jpg';img=base64.b64encode(p.read_bytes()).decode('ascii')
  figs.append(f'''<div><h4>UNet: сохранённый старый прогон на полном фото</h4><img loading="lazy" src="data:image/jpeg;base64,{img}" alt="Чек 21 старый прогон UNet"><p><span class="purple">■</span> WiredTableRecognition UNet: предсказанные ячейки. Время ≈216 мс без прогрева; условия отличаются от новых замеров. Полнота и точность ячеек не размечены.</p></div>''')
 cards.append(f'''<article><h2>Чек №{i}</h2><p class="warn">{esc(notes[i])}</p><p>PicoDet {x['pico_ms']:.1f} мс; найдено областей {len(x['boxes'])}. Данные ниже относятся к одному прогону каждого метода на том же ROI.</p><div class="figs">{''.join(figs)}</div><details><summary>Записанные числовые данные</summary><pre>{esc(json.dumps(x,ensure_ascii=False,indent=2))}</pre></details></article>''')
source='''Источники исследованных моделей: https://huggingface.co/microsoft/table-transformer-structure-recognition-v1.1-all ; https://huggingface.co/Xenova/table-transformer-structure-recognition-v1.1-all ; https://github.com/RapidAI/RapidTable ; https://huggingface.co/PaddlePaddle/RT-DETR-L_wired_table_cell_det_onnx ; https://huggingface.co/PaddlePaddle/SLANeXt_wired_onnx . Квантованная модель Xenova: revision 76c3afa174a0f36bafa9438934f57dcdb6e486a5, SHA256 83841e84bedb3af591a07888cf518333c88055ae0ab7bbd936c9289c5d8da82b.'''
doc=f'''<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Модели построения товарной сетки</title><style>body{{font:15px/1.45 system-ui;background:#f4f6f9;color:#182334;margin:0}}main{{max-width:1600px;margin:auto;padding:24px}}section,article{{background:#fff;border:1px solid #d9e0e9;border-radius:10px;padding:18px;margin:16px 0}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #d9e0e9;padding:8px;text-align:left;vertical-align:top}}.figs{{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}}img{{max-width:100%;max-height:1000px}}.orange{{color:#e99300}}.blue{{color:#0064ff}}.green{{color:#00a500}}.purple{{color:#cd00cd}}.warn{{background:#fff0d2;padding:10px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}}@media(max-width:850px){{.figs{{grid-template-columns:1fr}}}}</style></head><body><main><h1>Поиск новой модели построения товарной сетки</h1><section><h2>Вывод и ограничения</h2><p>Проверено 10 вариантов/подходов с учётом ранее выполненных опытов: шесть моделей в новом общем прогоне, вариант UNet с четырьмя потоками, два ранее испытанных метода и SLANeXt как неизмеренный кандидат. <b>Готового решения с подтверждённым покрытием и временем до 300 мс пока нет.</b> По скорости перспективны SLANet-plus и Table Transformer INT8; по визуальной близости некоторых ячеек — UNet, но он медленный. У всех есть существенные ошибки на сложных чеках.</p><p>Ниже оценка полноты — качественный визуальный осмотр, а не рассчитанный процент. Независимой разметки каждой ячейки и печатной линии нет. Число предсказанных ячеек, строк и столбцов не является метрикой качества. Для процента покрытия, пропущенных и лишних строк/столбцов нужны эталонные координаты и однозначное правило для обрезанных полей.</p><p>Ограничение 300 мс относится ко всей цепочке. Здесь в новых измерениях учтены только PicoDet и модель структуры; чтение фото, ROI чека, ориентация, проверка результата, передача и загрузка модели не включены. P90 на 9 наблюдениях ориентировочен, а единичные прогоны чувствительны к нагрузке.</p></section><section><h2>Сравнение качества и времени</h2><p>Порядок учитывает скорость и визуальную перспективность; это не рейтинг доказанной точности. Новые модели: 9 обработанных изображений с одним ROI и отдельный отказ №21; по одному прогону на модель. Медиана / P90 / максимум — сумма измеренного PicoDet и одной модели, мс. UNet CPU 4 использует сохранённые ROI и время PicoDet из предыдущего запуска, а также отдельный текущий прогон модели.</p><table><tr><th>Кандидат</th><th>Покрытие полей</th><th>Полнота строк</th><th>Столбцы и края</th><th>Время, мс</th></tr>{rows}</table></section><section><h2>Методика</h2><p>10 выбранных сложных и контрольных фотографий: №0, 2, 10, 16, 17, 21, 23, 32, 43, 45. PicoDet вызван по одному разу на каждую; у №21 таблица не найдена, поэтому модель на ROI не вызвана. Для остальных девяти каждая новая модель получила одинаковый исходный вырез, определённый PicoDet с запасом 4% ширины, минимум 26 px. Все модели выдают разные типы результатов: рамки ячеек или рамки строк/столбцов; их нельзя напрямую считать одинаковыми сетками.</p><p>CPU, Python 3.14, ONNX Runtime; OpenCV 4 потока; SLANet и Table Transformer — 4 потока ONNX, WiredTableRecognition базовый конфиг — настройка по умолчанию. Прогрев только на синтетическом изображении, OCR не использовался. Table Transformer: INT8-конверсия, вход с максимальной стороной 800, порог 0,5. Старые результаты имеют другие режимы и не смешаны с новым прогоном. Сам проект №18 не менялся; старый AutoGrid — из локальной копии.</p><p>{esc(source)}</p></section>{''.join(cards)}</main></body></html>'''
OUT.write_text(doc,encoding='utf8');print(OUT,'cases',len(cards),'bytes',OUT.stat().st_size)
