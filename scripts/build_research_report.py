"""Build one self-contained HTML report from measured results and TEMP renders."""
import base64
import html
import json
import os
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
TEMP=Path(os.environ['TEMP'])
read=lambda p:json.loads(Path(p).read_text(encoding='utf8'))
uv=read(TEMP/'grid_maker_uvdoc/results.json')
fl=read(TEMP/'grid_maker_flattener/results.json')
yo=read(TEMP/'grid_maker_table_yolo/results.json')
rt=read(ROOT/'reports/rtdetr/results.json')
inv=read(ROOT/'data/dataset_inventory.json')
index={x['sha256']:x for x in inv['images']}
rtidx={(x['case'],x['mode']):x for x in rt['results']}
flidx={x['case']:x for x in fl['images']}
uvmed=statistics.median(x['inference_ms'] for x in uv['images'])
flmed=statistics.median(x['scan_ms'] for x in fl['images'] if x['status']=='returned')
yomed=statistics.median(x['wall_ms'] for x in yo['images'] if x['status']=='detected')
rtmed=statistics.median(x['total_ms'] for x in rt['results'] if x['mode']=='original')
def embed(path):
    b=Path(path).read_bytes()
    ext=Path(path).suffix.lower()
    kind='png' if ext=='.png' else 'jpeg'
    return 'data:image/'+kind+';base64,'+base64.b64encode(b).decode('ascii')
def pic(path,label):
    return '<figure><img loading="lazy" src="'+embed(path)+'"><figcaption>'+html.escape(label)+'</figcaption></figure>'
out=ROOT/'reports'/'сравнение_2026-12-05.html'
out.parent.mkdir(exist_ok=True)
case_notes={
 'receipt_short_51040.jpg':'Короткий чек: прямоугольник включает заголовок, товар, НДС и итог; RT-DETR дополнительно выделяет крупные области вне таблицы.',
 'receipt_fold_36981.jpg':'Сгиб: прямоугольник охватывает основную таблицу, но не повторяет её искривлённые границы.',
 'receipt_long_grid.png':'Длинный чек: прямая рамка захватывает товарную область; границы имеют небольшой запас.',
 'receipt_29464.jpg':'Блокнот: YOLO выделяет товарную область; RT-DETR на всей фотографии выделяет и клетки фона, достигая предела 300 прогнозов.',
 'receipt_32596.jpg':'Короткая таблица: область включает итог, уточнение начала и конца требует проверки.',
 'receipt_six_columns.jpg':'Шесть столбцов: детектор выделяет область, но её структура и количество товарных строк не оценены.',
 'receipt_2142830460.jpg':'Таблица малого размера: рамка обнаружена; качество нарезки и полнота строк не проверены.',
 'receipt_2142830502.jpg':'Перспектива: прямоугольник покрывает область, но не следует наклону таблицы.'}
dewarp_notes={
 'receipt_short_51040.jpg':'UVDoc и Flattener изменяют масштаб; необходимо проверить сохранение всего чека и рамок.',
 'receipt_fold_36981.jpg':'У обеих моделей сетка визуально ровнее, но нижняя часть фотографии обрезана; товарные строки требуют детальной проверки.',
 'receipt_long_grid.png':'Flattener дал узкое изображение чека; мелкий текст и сохранность каждой строки необходимо проверить в полном разрешении.',
 'receipt_29464.jpg':'Обе обработки сохраняют заметную часть фона блокнота. UVDoc масштабирует и деформирует изображение; границы бумаги не выделены автоматически надёжно.',
 'receipt_32596.jpg':'Обе модели меняют перспективу; по изображению без эталонной карты нельзя доказать отсутствие геометрических ошибок.',
 'receipt_2142830502.jpg':'Flattener сильнее выделяет чек; UVDoc сохраняет больше окружающего фона. Точность геометрии не подтверждена.'}
page=['''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Grid Maker — сравнительное исследование</title><style>
body{font:16px/1.5 system-ui,Segoe UI,sans-serif;color:#202a36;margin:0;background:#f2f5f8}main{max-width:1500px;margin:auto;padding:28px}h1,h2{color:#14273f}h1{font-size:30px}.lead,.card{background:white;border-radius:12px;padding:20px;margin:16px 0;box-shadow:0 1px 4px #0002}table{border-collapse:collapse;width:100%;background:white}th,td{border:1px solid #d7e0ea;padding:8px;vertical-align:top;text-align:left}th{background:#eaf1f8}.tag{background:#fff0cc;padding:3px 8px;border-radius:5px}.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}figure{margin:0;background:#f4f6f8;padding:8px}img{display:block;width:100%;height:auto}figcaption{font-weight:600}small{color:#506070}code{overflow-wrap:anywhere}.note{border-left:5px solid #d59416;padding:10px 15px;background:#fff5dd}</style><main>
<h1>Поиск товарной таблицы и выпрямление чеков</h1><p>Предварительное исследование · 5 декабря 2026 · CPU · без OCR · Python 3.14</p>
<div class="lead"><h2>Заключение</h2><p><b>Самый перспективный из проверенных детекторов области — отдельный YOLO-модуль RapidTableDetection.</b> На восьми проверенных фотографиях он вернул по одной области; при визуальном просмотре области охватывали товарные таблицы, включая чек на блокноте. Он также включает заголовок и итог, не распознаёт товары и не строит сетку. Границы не сверены с подтверждённым эталоном. Медиана единичного запуска — '''+f'{yomed:.0f}'+''' мс; это уже близко к бюджету 500 мс для всего конвейера и не доказывает, что он достаточно быстр.</p>
<p><b>Наиболее интересный быстрый выпрямитель из проверенных — UVDoc.</b> На шести снимках одна инференс-операция занимала медианно '''+f'{uvmed:.0f}'+''' мс. Визуально результат часто ровнее, но у части изображений меняется масштаб и обрезаются края: нельзя считать коррекцию безопасной без проверки сохранности товаров и координат. Flattener показал пользу на длинном чеке, но заметно медленнее и иногда сохраняет лишний фон.</p>
<p class="note"><b>Это не итоговый рейтинг точности.</b> На данный момент нет подтверждённых эталонов и проведено только по одному запуску на изображение. Из восьми вариантов выпрямления ниже реально запущены два; остальные — кандидаты без численных результатов на наших чеках. Оба запущенных решения используют родственную архитектуру UVDocNet с разными весами и конвейерами.</p></div>
<h2>Приоритеты: поиск товарной области</h2><table><tr><th>Приоритет</th><th>Решение</th><th>Что измерено</th><th>Моя оценка</th></tr>
<tr><td>1</td><td>RapidAI YOLO, только object detector</td><td>8/8 выдали область; медиана '''+f'{yomed:.0f}'+''' мс</td><td>Перспективно для предварительного выделения, но это общая таблица, а не семантическое подтверждение товаров. Не выпрямляет и не находит ячейки.</td></tr>
<tr><td>2</td><td>Paddle RT-DETR-L Wired</td><td>8/8 вернули ячейки; медиана с подготовкой '''+f'{rtmed:.0f}'+''' мс</td><td>Интересен для ячеек в заданной области; на полном фото с блокнотом ошибочно выбирает фон. Не является самостоятельным товарным детектором.</td></tr>
<tr><td>3</td><td>RapidTableDetection полный</td><td>Предыдущие пробы: примерно 2–11 с</td><td>Даёт углы, но медленный; на коротком чеке неверно определил их ориентацию.</td></tr></table>
<p><small>Время YOLO включает подготовку и отбор рамок; RT-DETR — подготовку, inference и фильтрацию; загрузка моделей, чтение и рисование исключены. Разные настройки потоков и разные запуски не дают строгого сравнения скорости.</small></p>
<h2>Выпрямление: проверенные решения в порядке практического интереса</h2><table><tr><th>Решение</th><th>Факт на наших фото</th><th>Риски</th></tr>
<tr><td>1. Paddle UVDoc ONNX</td><td>6/6 вернули изображение, медиана inference '''+f'{uvmed:.0f}'+''' мс, 4 потока</td><td>Работает на всей фотографии; фон, обрезка и изменение масштаба. Самостоятельная обёртка воспроизводит подготовку PaddleX; точная паритетная проверка с PaddleX не проводилась.</td></tr>
<tr><td>2. Flattener 1.1.1 / веса 1.1.0</td><td>6/6 вернули результат; медиана полного scan '''+f'{flmed:.0f}'+''' мс</td><td>Медленно, на блокноте не удалил фон, часть снимков кадрирована. Это родственная UVDocNet архитектура, не независимая архитектура UVDoc.</td></tr></table>
<p><small>UVDoc: BGR float/255, оригинальное разрешение, ONNX Runtime CPU; время — только inference, дополнительно измерялась подготовка. Flattener: нативный конвейер scan включает поиск страницы и ориентацию, поэтому величины не равноценны. Загрузка моделей отдельно; без прогрева и повторов.</small></p>
<h2>Другие найденные варианты выпрямления</h2><p>Ниже — перспективные кандидаты для дальнейшего запуска, а не проверенные результаты. Неизвестные совместимость, лицензии весов и скорость на этом CPU не предполагаются.</p><table><tr><th>Кандидат</th><th>Почему рассматривается</th><th>Фактический статус</th></tr>
<tr><td>3. ForCenNet</td><td>Коррекция с учётом переднего плана; актуальна для чека на сложном фоне.</td><td>Найден официальный репозиторий; веса и CPU-запуск не проверены.</td></tr>
<tr><td>4. D2Dewarp</td><td>Использует горизонтальную и вертикальную геометрию, потенциально полезную для таблиц.</td><td>Найден авторский код; веса и CPU-запуск не проверены.</td></tr>
<tr><td>5. DocScanner</td><td>Прогрессивная коррекция и доступный авторский код.</td><td>Авторы описывают GPU/PyTorch-реализацию и веса DocScanner-L; запуск на Python 3.14 CPU не проверен.</td></tr>
<tr><td>6. DocTr / GeoTr</td><td>Нейросетевая геометрическая коррекция документа.</td><td>Авторский код и указания на веса; запуск не проверен.</td></tr>
<tr><td>7. Marior</td><td>Удаление полей и итеративная коррекция.</td><td>Авторский код найден; веса и CPU-запуск не проверены.</td></tr>
<tr><td>8. DewarpNet</td><td>Классическая нейросетевая модель выпрямления с 3D/2D регрессией.</td><td>Авторский код найден; совместимость и веса не проверены.</td></tr></table>
<h2>Все восемь фотографий: поиск таблицы</h2><p>Оранжевая рамка — отдельный YOLO-детектор. Фиолетовые рамки — результат RT-DETR для ячеек на исходной фотографии. Количество рамок не означает количество товаров.</p>''']
for x in yo['images']:
    name=x['case']; r=rtidx[(name,'original')]
    page.append('<div class="card"><h3>'+html.escape(name)+'</h3><p>'+html.escape(case_notes[name])+'</p><p>YOLO: '+f"{x['wall_ms']:.0f}"+' мс, рамок: '+str(len(x['boxes']))+'; RT-DETR: '+f"{r['total_ms']:.0f}"+' мс, ячеек: '+str(r['cell_count'])+'.</p><div class="gallery">'+pic(TEMP/'grid_maker_table_yolo'/Path(x['output']).name,'YOLO: область таблицы')+pic(ROOT/'reports/rtdetr'/r['overlay'],'RT-DETR: ячейки на полной фотографии')+'</div></div>')
page.append('<h2>Шесть фотографий: выпрямление</h2><p>На каждом примере слева исходная фотография, затем два результата. Сохранность всех данных и геометрия не подтверждены эталоном; моя оценка — визуальная.</p>')
for x in uv['images']:
    name=x['case']; f=flidx[name]
    orig=ROOT/index[x['sha256']]['path']
    page.append('<div class="card"><h3>'+html.escape(name)+'</h3><p>'+html.escape(dewarp_notes[name])+'</p><p>UVDoc inference: '+f"{x['inference_ms']:.0f}"+' мс; Flattener полный scan: '+f"{f['scan_ms']:.0f}"+' мс.</p><div class="gallery">'+pic(orig,'Исходная фотография')+pic(x['output'],'Paddle UVDoc')+pic(f['output'],'Flattener')+'</div></div>')
page.append('''<h2>Методика, ограничения и источники</h2><div class="card"><p>Уникальные фото выбраны из ранее сохранённого реестра проекта №19; 8 регрессионных изображений для поиска таблицы, те же 6 для выпрямления. Все изображения и результаты встроены в этот HTML. OCR и логика поиска сетки проекта №18 не применялись. Результаты проекта №18 не считаются эталоном. Категории и принадлежность фотографий к одним документам пока не подтверждены.</p>
<p>Технические версии: Python 3.14; ONNX Runtime CPU; RapidTableDetection 1.0.3 (у пакета заявлено Python &lt;3.13, применён экспериментальный обход); UVDoc SHA-256 <code>54cab30dc2cf347b4f3d6971c833b1c3d84f5ef17280f1f6d15796bff20e63d6</code>; RT-DETR SHA-256 <code>bf5490020512a31f43813d90feadae9526a2c3474ffe807571f2c23594f5958f</code>; YOLO SHA-256 <code>4f50f50658df28e7d1ff5d6b57de137ee95d46845e6f0775ba8c9d0a15650acd</code>; Flattener dewarp SHA-256 <code>34dae2641b43d1f6a7961b6842517e6d22f4115f711abcc9f0bc9c5c8b7b2604</code>. Веса проверены по реестрам издателей.</p>
<p>Источники (адреса приведены для идентификации моделей):<br>https://github.com/RapidAI/RapidTableDetection<br>https://huggingface.co/PaddlePaddle/RT-DETR-L_wired_table_cell_det_onnx<br>https://huggingface.co/PaddlePaddle/UVDoc_onnx<br>https://github.com/deveworld/flattener<br>https://github.com/caipeng328/ForCenNet<br>https://github.com/xiaomore/D2Dewarp<br>https://github.com/fh2019ustc/DocScanner<br>https://github.com/fh2019ustc/DocTr<br>https://github.com/ZZZHANG-jx/Marior<br>https://github.com/cvlab-stonybrook/DewarpNet</p>
<p>Порядок вариантов отражает предварительное экспертное суждение на основе описанных проб, а не статистический рейтинг. Для подтверждения нужны размеченные товарные таблицы, отдельная проверка первой/последней строки, повторные замеры, сохранность исходных границ и проверка на полном наборе. Кандидаты без запуска нельзя считать слабыми по качеству.</p></div></main></html>''')
out.write_text('\n'.join(page),encoding='utf8')
print(out, out.stat().st_size, 'bytes')
