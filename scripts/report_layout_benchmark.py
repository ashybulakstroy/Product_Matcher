"""Generate a single HTML with all benchmark data and embedded images."""
import base64
import html
import json
import statistics
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
p=json.loads((ROOT/'reports/layout_benchmark_results.json').read_text(encoding='utf8'))
y=json.loads((ROOT/'reports/yolo11_benchmark_results.json').read_text(encoding='utf8'))
variants=[('picodet_table','PicoDet_layout_1x_table'),('picodet_3cls','PicoDet-S_layout_3cls'),
          ('rapid_yolo','RapidAI YOLO11-L'),('yolo11n_doc_layout','YOLO11 Nano DocLayNet'),
          ('yolo11s_doc_layout','YOLO11 Small DocLayNet'),('yolo11m_doc_layout','YOLO11 Medium DocLayNet'),
          ('pp_doclayout_cubic','PP-DocLayout-S ONNX')]
ys={name:{r['sha256']:r for r in info['results']} for name,info in y['models'].items()}
real=[s for s in p['samples'] if not s['sha256'].startswith('338ac90fa8fe')]
def get(sample,key): return sample['models'][key] if key in sample['models'] else ys[key][sample['sha256']]
def embedded(path):return 'data:image/jpeg;base64,'+base64.b64encode(Path(path).read_bytes()).decode('ascii')
def jobs(s):
    return '; '.join(('Архив №18: ' if x['type']=='job_error' else 'Эксперимент №18 '+str(x.get('mode'))+': ')+x['error'] for x in s['jobs'])
notes={
'3475c96f19ef':'Исходная сетка проекта №18 не подтверждена. YOLO11 Medium и PP-DocLayout-S не выдали рамку при пороге 0,5.',
'0a898581c896':'Небольшая таблица: Nano, Small и Medium не выдали рамку при пороге 0,5; PicoDet и RapidAI нашли область.',
'e88d47153ee2':'Длинный чек: PicoDet-S 3cls захватил много фона слева и его правая граница пересекает нижнюю часть таблицы; Nano, Small и Medium захватили не всю высоту таблицы.',
'338ac90fa8fe':'Пустое изображение — отрицательный контроль, не фотография чека; отсутствие рамки является ожидаемым.',
'cbacdf2169cf':'Короткий чек; сравнивайте полноту и запас границ — модели находят область, но границы не подтверждены.',
'7cab088bfa5e':'Длинный чек; прямоугольные рамки на наклонённой таблице не описывают фактическую геометрию сетки.',
'cb1c685372c8':'Таблица на коротком чеке: все три версии YOLO11 DocLayNet не выдали рамку при пороге 0,5; PicoDet и RapidAI нашли область.',
'732d7e5e9d1f':'Ошибки №18 относились к экспериментальным масштабированным режимам. Нужно проверить, не теряются ли края таблицы.',
'619536759eda':'Чек на клетчатом блокноте: модели области не принимают соседние клетки за независимые найденные таблицы на этом изображении.',
'56ae066d2d0d':'Чек с изгибом. Прямоугольник не следует кривизне бумаги; точное обрезание нужно проверять отдельно.',
'7d0594169edb':'Самый длинный чек: обе модели PicoDet не выдали рамку при пороге 0,5; Nano и Small выделили только нижнюю часть таблицы, Medium и RapidAI выделили большую область.'}
def stats(key):
    rs=[get(s,key) for s in real]
    return sum(r['status']=='detected' for r in rs),statistics.median(r['wall_ms'] for r in rs)
rows=[]
for key,label in variants:
    found,median=stats(key)
    comments={
      'picodet_table':'Перспективен по скорости; пропущен длинный чек, точность краёв не подтверждена.',
      'picodet_3cls':'Самый быстрый из запущенных; пропущен длинный чек, на другом длинном чеке рамка захватила фон и пересекла правый край.',
      'rapid_yolo':'Все десять фото получили рамку; медленнее. Подтверждённой оценки полноты строк нет.',
      'yolo11n_doc_layout':'Быстрый; два фото без рамки, на длинных чеках встречается усечение таблицы.',
      'yolo11s_doc_layout':'Два фото без рамки; усечение на длинных таблицах.',
      'yolo11m_doc_layout':'Три фото без рамки; медленнее Nano и Small, на одном длинном чеке рамка частичная.',
      'pp_doclayout_cubic':'1/10 при официальной cubic-подготовке; сторонняя ONNX-конверсия не сверена с Paddle.'}[key]
    rows.append(f'<tr><td>{html.escape(label)}</td><td>{found}/10</td><td>{median:.1f}</td><td>{comments}</td></tr>')
page=['''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Сравнение детекторов товарной таблицы</title><style>body{font:16px/1.5 system-ui,Segoe UI,sans-serif;background:#eef2f5;color:#182633;margin:0}main{max-width:1700px;margin:auto;padding:24px}section{background:white;padding:20px;margin:18px 0;border-radius:10px}h1,h2{color:#183657}.warning{background:#fff2d1;padding:12px}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd6df;padding:7px;text-align:left;vertical-align:top}.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:8px}figure{margin:0;background:#f5f7f9;padding:6px}img{max-width:100%;height:auto;display:block}figcaption{font-weight:600}code{overflow-wrap:anywhere}</style><main><h1>Сравнение детекторов области товарной таблицы</h1><p>10 проблемных фотографий проекта №18 и один пустой контроль · CPU · 5 декабря 2026</p><section><h2>Моё заключение</h2><p><b>PicoDet_layout_1x_table</b> — перспективный кандидат: на 9 из 10 фотографий выдал область, медиана около 67 мс. Но длинный чек пропущен; границы найденных областей требуют подтверждения. <b>PicoDet-S_layout_3cls</b> работает быстрее, но также пропускает длинный чек, а на другом длинном чеке рамка захватила фон и пересекла правую часть таблицы.</p><p><b>RapidAI YOLO11-L</b> вернул рамку для всех 10 фотографий, но в этом запуске оказался заметно медленнее. YOLO11 Nano/Small/Medium с весами DocLayNet часто быстрее, однако не нашли некоторые таблицы, а на длинных чеках порой выделяли только часть товаров. PP-DocLayout-S нашёл область только на одной фотографии при пороге 0,5; паритет ONNX-конверсии с оригиналом Paddle ещё не подтверждён.</p><p class="warning">Количество выданных рамок — <b>не точность</b>: модель может обнаружить лишь часть товарной таблицы. Подтверждённой эталонной разметки ещё нет. Все варианты обнаруживают прямоугольную область, не внутреннюю сетку, не количество товаров и не факт корректной нарезки. Результаты показывают приоритет для проверки, а не доказанного победителя.</p></section>
<section><h2>Сводка: сначала более перспективные варианты</h2><table><tr><th>Модель</th><th>Выдала хотя бы одну рамку</th><th>Медиана полного вызова, мс</th><th>Проверенные ограничения</th></tr>'''+''.join(rows)+'''</table><p><small>Единичные вызовы на тех же десяти фотографиях; чтение исходного файла, загрузка модели и рисование рамок исключены. Четыре CPU-потока, порог table 0,5. Первому вызову YOLO11 сопутствует первоначальная настройка Ultralytics; медиана включает его. Разные реализации ONNX Runtime и PyTorch, а также нативные размеры входа отличаются; это предварительное сопоставление, а не строгий замер мощности архитектур.</small></p></section>
<section><h2>Что именно тестировалось</h2><ul><li>PicoDet_layout_1x_table: сторонняя конверсия OAR-OCR, размер входа 800×608, RGB, cubic; 1 класс table.</li><li>PicoDet-S_layout_3cls: сторонняя конверсия OAR-OCR, 480×480, RGB, cubic; класс table=1.</li><li>PP-DocLayout-S: указанная пользователем сторонняя конверсия stefanj0, 480×480. Основная строка использует cubic из исходной конфигурации Paddle; дополнительно испытана bilinear-подготовка из карточки конверсии — на 10 реальных фото она дала 0/10 рамок при 0,5.</li><li>YOLO11 Nano/Small/Medium: авторские веса Armaggheddon, дообученные на DocLayNet (класс Table), PyTorch CPU, imgsz=1280, нативный режим прямоугольного входа. Это не стандартные COCO-веса, поэтому опубликованные скорости 56,1/90/183,2 мс не являются нашими результатами.</li><li>RapidAI YOLO11-L: ранее выбранные веса детектора таблицы из RapidTableDetection, ONNX Runtime; не строит сетку ячеек.</li></ul><p>Указанные автором 97,5% mAP и опубликованные скорости относятся к его данным и оборудованию; они не являются оценками на этих чеках. Конверсии проверены по SHA-256 релизов, но побайтовая или численная эквивалентность оригинальным Paddle-весам не проверялась. YOLO11 распространяется через Ultralytics; условия коммерческого использования и совместимость лицензий кода/весов необходимо проверить отдельно.</p></section>
<h2>Все фотографии и результаты</h2><p>На каждой строке — результаты всех семи вариантов. Оранжевая рамка — найденный прямоугольник; отсутствие рамки означает, что после порога 0,5 класс table не найден. Это не эталон.</p>''']
for s in p['samples']:
    ident=s['sha256'][:12]; page.append('<section><h2>'+html.escape(ident)+'</h2><p>'+html.escape(notes.get(ident,'Требуется ручная проверка.'))+'</p><p><small>'+html.escape(jobs(s))+'</small></p><div class="gallery">')
    for key,label in variants:
        r=get(s,key)
        if r.get('overlay'):
            boxes=r.get('boxes',[])
            score=', '.join(f"{b['score']:.2f}" for b in boxes) if boxes else 'нет'
            page.append('<figure><img loading="lazy" src="'+embedded(r['overlay'])+'"><figcaption>'+html.escape(label)+'</figcaption><small>'+html.escape(r['status'])+' · '+f"{r['wall_ms']:.0f}"+' мс · уверенность '+score+'</small></figure>')
        else:page.append('<figure><figcaption>'+html.escape(label)+'</figcaption><small>'+html.escape(r.get('error','нет результата'))+'</small></figure>')
    page.append('</div></section>')
page.append('''<section><h2>Происхождение и ограничения</h2><p>Фотографии собраны из архивных ошибок сетки/столбцов и экспериментальных отказов проекта №18; это не весь архив и не случайная выборка. Повторы объединены по декодированным пикселям. Ошибки экспериментальных вариантов не означают отказ штатного алгоритма. Пустой контроль исключён из знаменателя 10 фотографий.</p><p>Источники моделей: https://huggingface.co/PaddlePaddle/PicoDet_layout_1x_table ; https://huggingface.co/PaddlePaddle/PicoDet-S_layout_3cls ; https://github.com/GreatV/oar-ocr/releases/tag/v0.3.0 ; https://huggingface.co/stefanj0/PP-DocLayout-S-ONNX ; https://huggingface.co/Armaggheddon/yolo11-document-layout ; https://github.com/RapidAI/RapidTableDetection .</p><p>Подтвердить точность можно после разметки истинной товарной области, проверки первого и последнего товара, допуска на края, и расчёта IoU/доли полных областей на фиксированном наборе. Времена и координаты всех рамок сохранены вместе с воспроизводимыми скриптами в проекте.</p></section></main></html>''')
dest=ROOT/'reports'/'сравнение_детекторов_pico_yolo11.html'
dest.write_text('\n'.join(page),encoding='utf8')
print(dest,dest.stat().st_size)
