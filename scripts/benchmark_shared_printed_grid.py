"""Run the printed-grid experiment locally and produce one self-contained report."""
import argparse
import base64
from collections import defaultdict
import html
import json
from pathlib import Path
import statistics
import time

import cv2
import numpy as np

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[1] / 'App' / 'grid')]

from compare_saved_successful_grids import REFS, evaluate, extract_reference, iou, read_image
from long_receipt_grid import FairScanPaper, LONG_RATIO, LongReceiptFallback
from printed_rule_grid import line_mask
from receipt_grid_pipeline import elapsed, model, solve
from receipt_processing_set import active_cases
from receipt_roi_validator import ReceiptValidator


ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "reports/длинные_чеки_общий_маршрут.html"
BASELINE = ROOT / "reports/проверка_обрезания_ячеек_данные.json"
LABEL = "UNet + печатные границы"
FIELD_NAMES = ("Номер", "Наименование", "Количество", "Цена")
# Hand-marked regions in the original pixels of receipt 1. They contain the
# last line of three printed descriptions that the original crops cut through.
INK_REGIONS = {
    1: [[111,764],[301,757],[302,775],[111,782]],
    2: [[114,811],[191,810],[192,828],[115,831]],
    3: [[115,840],[316,831],[319,849],[116,857]],
}


def evaluate_candidate(reference, cells):
    if not reference:
        return None
    metric = evaluate(reference,cells)
    rows = len(set(r["row"] for r in reference))
    metric["expected_with_header"] = 4*(rows+1)
    metric["same_cell_count"] = len(cells)==metric["expected_with_header"]
    return metric


def contours(view, polygons, xy, color, thickness=1):
    for poly in polygons:
        cv2.polylines(view,[np.rint(np.asarray(poly)-xy).astype(np.int32)],True,color,thickness,cv2.LINE_AA)


def picture(image, alt, legend=None):
    h,w = image.shape[:2]
    ratio = min(1,1450/max(h,w))
    if ratio < 1:
        image = cv2.resize(image,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
    img = base64.b64encode(cv2.imencode(".jpg",image,[cv2.IMWRITE_JPEG_QUALITY,87])[1]).decode("ascii")
    caption = f"<br>{legend}" if legend else ""
    return f'<figure><img loading="lazy" alt="{html.escape(alt)}" src="data:image/jpeg;base64,{img}"><figcaption>{alt}{caption}</figcaption></figure>'


def cut_cell(image, polygon):
    points = np.asarray(polygon)
    x,y,w,h = cv2.boundingRect(points.astype(np.float32))
    x,y = max(0,x),max(0,y)
    view = image[y:y+h,x:x+w].copy()
    if not view.size:
        return None
    mask = np.zeros(view.shape[:2],np.uint8)
    cv2.fillPoly(mask,[np.rint(points-[x,y]).astype(np.int32)],255)
    view[mask==0] = 255
    return view


def ink_coverage(image, sample, predictions):
    sample = np.asarray(sample,dtype=np.int32)
    x,y,w,h = cv2.boundingRect(sample)
    margin=10
    x,y,w,h = x-margin,y-margin,w+2*margin,h+2*margin
    view = cv2.cvtColor(image[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(view,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                cv2.THRESH_BINARY_INV,17,14)
    region = np.zeros_like(ink)
    cv2.fillPoly(region,[sample-[x,y]],255)
    ink = (ink>0)&(region>0)
    counts = []
    for polygon in predictions:
        crop = np.zeros_like(region)
        cv2.fillPoly(crop,[np.rint(np.asarray(polygon)-[x,y]).astype(np.int32)],255)
        counts.append(int(np.count_nonzero(ink & (crop>0))))
    return int(ink.sum()),counts


def proof_pair(image, old, cells, index, row, col):
    pos = row*4+col
    if pos >= len(cells) or not old:
        return "",None
    chosen = cells[pos]
    previous = max(old,key=lambda poly:iou(poly,chosen))
    crops = [cut_cell(image,poly) for poly in (previous,chosen)]
    if any(crop is None for crop in crops):
        return "",None
    labels = ("Старый UNet 512, прямоугольный кроп",f"{LABEL}, кроп по контуру")
    figures = "".join(picture(cv2.resize(im,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST),
                              f"{label}. Строка {row}, {FIELD_NAMES[col].lower()}")
                      for label,im in zip(labels,crops))
    audit = None
    details = ""
    if index==1 and col==1 and row in INK_REGIONS:
        mask,counts = ink_coverage(image,INK_REGIONS[row],(previous,chosen))
        audit = {"row":row,"region":INK_REGIONS[row],"ink_pixels":mask,
                 "old_retained":counts[0],"new_retained":counts[1]}
        if mask:
            details = (f"<p>В отмеченном фрагменте текста сохранено тёмных пикселей {counts[0]}/{mask}"
                       f" старым кропом и {counts[1]}/{mask} новым.</p>")
    return f'<div class="grid crops">{figures}</div>{details}',audit


def visual_case(image, result, reference, baseline):
    im_h,im_w = image.shape[:2]
    roi = result["roi"]
    old = baseline.get("predictions",[])
    reference_polys = [r["poly"] for r in reference]
    if roi:
        x0,y0,x1,y1 = roi
        margin = 12
        x0,y0,x1,y1 = max(0,x0-margin),max(0,y0-margin),min(im_w,x1+margin),min(im_h,y1+margin)
    else:
        x0,y0,x1,y1 = 0,0,im_w,im_h
    original = image[y0:y1,x0:x1].copy()
    best = original.copy()
    contours(best,result["cells"],[x0,y0],(237,105,5))
    for line in result["rules"]:
        if line["source"] == "image_edge":
            cv2.polylines(best,[np.rint(np.array(line["polyline"])-[x0,y0]).astype(np.int32)],
                          False,(0,136,243),2,cv2.LINE_AA)
    legend = '<span class="blue">■ Синий</span> — UNet + печатные границы, общие границы ячеек. <span class="orange">■ Оранжевый</span> — граница кадра вместо невидимой линии, где она использована. Линии могут перекрываться.'
    alt = "Прогноз сетки" if result["cells"] else "Исходный снимок, сетка не построена"
    figures = picture(best,alt,legend if result["cells"] else None)
    if result["route"]=="fairscan_tiled":
        # The original and the overlaid route use the same visible crop.
        figures += picture(original,"Исходный фрагмент с таблицей")
        paper = image.copy()
        contours(paper,[result["paper"]["outline"]],[0,0],(0,136,243),2)
        figures += picture(paper,"Оценка формы бумаги",
                           '<span class="orange">■ Оранжевый</span> — повёрнутый прямоугольник FairScan для измерения сторон бумаги.')
    if old:
        before = original.copy()
        contours(before,reference_polys,[x0,y0],(35,165,0))
        contours(before,old,[x0,y0],(225,0,220))
        figures += picture(before,"Предыдущий результат",'<span class="magenta">■ Фиолетовый</span> — старый UNet 512, прямоугольники. <span class="green">■ Зелёный</span> — сохранённые области успешного результата проекта №18. Линии могут перекрываться.')
    return f'<div class="grid">{figures}</div>'


REASONS = {
    "roi_missing":"PicoDet не нашёл область таблицы",
    "roi_ambiguous":"PicoDet нашёл несколько областей",
    "grid_profile_missing":"линии не образовали надёжную сетку из четырёх или шести столбцов",
    "grid_intersections_invalid":"линии пересекаются или ячейки слишком узкие",
    "weak_printed_support":"у части линий мало подтверждения в пикселях",
    "table_end_uncertain":"есть расхождение между концами таблицы и последней строкой",
    "at_image_edge":"граница таблицы близка к краю кадра",
    "paper_geometry_unreliable":"по маске FairScan не удалось надёжно измерить бумагу",
    "paper_angle_unsupported":"длинная бумага снята под слишком большим углом",
    "missing_table_on_regular_paper":"PicoDet пропустил таблицу, FairScan не обнаружил длинный чек",
}
STATES = {"candidate_supported":"проверки пройдены",
          "visible_part_only":"возвращена видимая часть",
          "not_confident":"неуверенный результат"}


def time_string(values):
    if not values:
        return "—"
    return f"{statistics.median(values):.1f} / {np.percentile(values,90):.1f} / {max(values):.1f}"


def summary_table(cases):
    current = [c for c in cases if c["evaluation"]]
    fields = sum(c["evaluation"]["reference_fields"] for c in current)
    matches = sum(c["evaluation"]["matched_fields"] for c in current)
    full = sum(c["evaluation"]["matched_fields"]==c["evaluation"]["reference_fields"] for c in current)
    same = sum(c["evaluation"]["same_cell_count"] for c in current)
    rows = sum(c["evaluation"]["rows_total"] for c in current)
    complete_rows = sum(c["evaluation"]["rows_all_fields_matched"] for c in current)
    old = [c["baseline_evaluation"] for c in current]
    qualified = [c for c in current if c["state"]=="candidate_supported"]
    qualified_fields = sum(c["evaluation"]["reference_fields"] for c in qualified)
    qualified_matches = sum(c["evaluation"]["matched_fields"] for c in qualified)
    oldmatches = sum(x["matched_fields"] for x in old)
    extra = sum(c["evaluation"]["unmatched_predictions_in_window"] for c in current)
    oldextra = sum(x["unmatched_predictions_in_window"] for x in old)
    old_same = sum(x["same_cell_count"] for x in old)
    old_full = sum(x["matched_fields"]==x["reference_fields"] for x in old)
    old_rows = sum(x["rows_all_fields_matched"] for x in old)
    n = len(current)
    return f"""<table><thead><tr><th>Метод</th><th>Поля при IoU ≥ 0,5</th><th>Строки с 4 совпавшими полями</th><th>Все поля совпали, файлы</th><th>Ожидаемое число ячеек с шапкой, файлы</th><th>Несопоставленные внутри области</th></tr></thead>
<tbody><tr><td>{LABEL}</td><td>{matches}/{fields} ({100*matches/fields:.1f}%)</td><td>{complete_rows}/{rows}</td><td>{full}/{n}</td><td>{same}/{n}</td><td>{extra}</td></tr>
<tr><td>Старый UNet 512</td><td>{oldmatches}/{fields} ({100*oldmatches/fields:.1f}%)</td><td>{old_rows}/{rows}</td><td>{old_full}/{n}</td><td>{old_same}/{n}</td><td>{oldextra}</td></tr></tbody></table>
<p>Автоматические проверки прошли {len(qualified)}/{n} файлов с сохранёнными полями. Среди принятых кандидатов сопоставлено {qualified_matches}/{qualified_fields} сохранённых полей. Для таблицы выше учитываются и принятые, и неуверенные прогнозы. Одинаковое число ячеек может скрывать одновременно пропуск и лишнюю строку.</p>"""


def build_report(cases, cards, baseline, prior, output):
    sizes = [case["timings_ms"]["total"] for case in cases]
    subset = [case["timings_ms"]["total"] for case in cases if case["evaluation"]]
    old = [case["timings_ms"]["base"] for case in baseline.values()]
    stages = {"read_decode":"Чтение и декодирование","picodet":"Поиск области PicoDet",
              "fairscan":"FairScan, только при пропуске PicoDet",
              "unet":"Подготовка и вывод UNet","trace":"Кривые по маске",
              "pixel_refinement":"Уточнение по пикселям и поиск пропусков",
              "polygon_and_checks":"Полигоны и проверки"}
    stage_rows = "".join(
        f"<tr><td>{label}</td><td>{time_string(values)}</td><td>{len(values)}</td></tr>"
        for k,label in stages.items() if (values:=[c["timings_ms"][k] for c in cases if k in c["timings_ms"]]))
    statuses = defaultdict(list)
    reasons = defaultdict(list)
    for c in cases:
        statuses[c["state"]].append(c["index"])
        for reason in c["reasons"]:
            reasons[reason].append(c["index"])
    def grouped_rows(mapping, labels):
        return "".join(f"<tr><td>{name}</td><td>{len(mapping[key])}</td><td>{', '.join(map(str,mapping[key])) or '—'}</td></tr>"
                       for key,name in labels.items())
    main_ids = (21,32,43,17,10,45,25,1,12,13,2)
    ordered = [*main_ids, *(c["index"] for c in cases if c["index"] not in main_ids)]
    contents = "".join(cards[i] for i in ordered if i in cards)
    data = json.dumps(cases,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
    above = [str(c["index"]) for c in cases if c["timings_ms"]["total"]>300]
    details = []
    for c in cases:
        if c["index"] not in (21,32,43,45,17):
            continue
        shape = f'{c["row_count"]} × {c["columns"]}' if c.get("cells") else "—"
        ratio = f'{c["paper"]["ratio"]:.2f}' if c.get("paper") else "—"
        method = "FairScan → UNet" if c["route"]=="fairscan_tiled" else "PicoDet → UNet"
        details.append(
            f'<tr><td>{c["index"]}</td><td>{method}</td><td>{ratio}</td><td>{shape}</td>'
            f'<td>{c.get("tile_count","—")}</td><td>{c["timings_ms"]["total"]:.1f}</td></tr>'
        )
    performance_note = ""
    if prior:
        earlier = [c["timings_ms"]["total"] for c in prior]
        earlier_over = sum(t>300 for t in earlier)
        performance_note = (f"<p>Предыдущий прогон с теми же размерами входа до добавления шести столбцов "
                            f"дал {time_string(earlier)} мс и {earlier_over}/{len(earlier)} превышений. "
                            "В этом прогоне на части файлов одновременно выросло время PicoDet и UNet. "
                            "Эти замеры приведены отдельно. Программная гарантия 300 мс отсутствует.</p>")
    html_text = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Длинные чеки в общей обработке</title>
<style>
body{{margin:0;background:#f3f6f8;color:#122738;font:16px/1.55 system-ui,sans-serif}}
main{{max-width:1320px;margin:auto;padding:clamp(10px,3vw,40px)}} h1,h2{{line-height:1.15}}
section,article{{margin:18px 0;padding:clamp(12px,2vw,26px);background:white;border:1px solid #d6e0e5;border-radius:12px}}
table{{width:100%;border-collapse:collapse}} td,th{{text-align:left;padding:8px;border-bottom:1px solid #d6e0e5;vertical-align:top}}
.scroll{{overflow-x:auto}} .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,380px),1fr));gap:20px;align-items:start}}
figure{{margin:0}} img{{display:block;max-width:100%;height:auto}} figcaption{{font-size:.91rem;margin:7px 0 12px}}
.crops{{padding:12px;background:#eff4f7;border-radius:8px;margin:14px 0}} .magenta{{color:#9f008b}} .green{{color:#087649}}
.blue{{color:#085aaf}} .orange{{color:#a64f05}} details summary{{cursor:pointer;font-weight:700}}
</style></head><body><main><h1>Длинные чеки в общей обработке</h1>
<section><h2>Обработка длинного чека при пропуске PicoDet</h2>
<p>PicoDet по-прежнему ищет область товарной таблицы первым. Если он вернул одну область, используется обычный построитель сетки. Если он не нашёл таблицу, FairScan измеряет <b>длинную сторону бумаги / короткую</b> по повёрнутому прямоугольнику маски. Видимая бумага считается длинной при отношении не ниже {LONG_RATIO:.1f} и достаточно сплошной маске. При слабой маске длина неизвестна.</p>
<p>Построитель делит длинную область на перекрывающиеся участки. Маски объединяются в центральной части перекрытия до построения ячеек. Одна сетка уточняется по напечатанным линиям на исходных пикселях. Боковой кадр поворачивается перед обработкой, и координаты возвращаются на фотографию. Обе ветки выдают те же полигоны, статусы и замеры в формате текущей обработки.</p>
<div class="scroll"><table><tr><th>Чек №</th><th>Маршрут</th><th>Длина / ширина бумаги FairScan</th><th>Строки с шапкой × столбцы</th><th>Участки</th><th>Время, мс</th></tr>{''.join(details)}</table></div>
<p>Рабочая выборка содержит {len(cases)} файла. Из группы без сетки оставлен №21. Исключены №33 (другой файл с тем же снимком), №37 (пустой кадр) и №54–56 (фрагменты отдельных ячеек). Номера исходного реестра сохранены. №21 проверен визуально по видимым печатным линиям, включая шапку, 29 товарных строк и строку НДС. Для него в сравнении с проектом №18 отсутствуют сохранённые эталонные ячейки.</p></section>
<section><h2>Сравнение на чеках с сохранёнными результатами</h2>
<p>WiredTableRecognition UNet выделяет горизонтальные и вертикальные границы. Границы уточняются по тёмным линиям на исходном фото. Соседние ячейки делят одну кривую. Для длинных областей высотой более 2,65 ширины применяется обработка перекрывающимися участками. Для длинных и почти квадратных областей вход модели масштабируется до 448 пикселей по длинной стороне, для остальных — до 512. Проверены два печатных формата, на четыре и шесть столбцов.</p>
<div class="scroll">{summary_table(cases)}</div>
<p>В сравнении 23 файла с сохранённым успешным распознаванием из проекта №18, в том числе №0 и №23 с одним снимком в двух ориентациях. Использованы только сохранённые координаты. IoU — пересечение, делённое на объединение областей. Оценка использует однозначное сопоставление и не проверяет читаемость каждого символа. Шапка входит в ожидаемое число ячеек. Отдельный блок общего итога исключён. Показатели для старого UNet пересчитаны по сохранённым прогнозам.</p>
<p>Для остальных {len(cases)-len(subset)} файлов показан результат и статус. Полнота для этих файлов не подсчитывается. На №1 кропы сохранены вместе с примерами срезанного текста из старого прогона. На №43 исчезли лишние рамки справа. На длинном №32 сетка собрана из двух перекрывающихся участков. На №45 программа восстановила три разделителя по пикселям. №25 содержит шесть столбцов. На №10 и №17 проверялась видимая часть у края кадра. Данные подходят для отбора кандидата. Проверку полноты и сохранности печатного текста на независимых снимках ещё предстоит провести.</p></section>
<section><h2>Затраты времени</h2><p>Медиана / P90 / максимум, мс. CPU, четыре потока OpenCV, ONNX Runtime и PyTorch, Python 3.14. Неактивные потоки ONNX Runtime освобождают CPU между этапами. По одному измеряемому проходу на файл после прогрева на синтетическом изображении. Суммарное время включает все этапы в таблице. Загрузка, сравнение с сохранёнными полями, копирование кропов, сериализация, интерфейс и OCR исключены. Выпрямление отдельной моделью не выполнялось. Синхронные вызовы моделей не прерываются по истечении 300 мс.</p>
<div class="scroll"><table><tr><th>Этап</th><th>Медиана / P90 / максимум</th><th>Число измерений</th></tr>{stage_rows}
<tr><td><b>Вся измеренная цепочка на {len(sizes)} файлах</b></td><td>{time_string(sizes)}</td><td>{len(sizes)}</td></tr>
<tr><td>Вся цепочка на 23 файлах с сохранёнными полями</td><td>{time_string(subset)}</td><td>{len(subset)}</td></tr>
<tr><td>Старый UNet 512, отдельный прогон</td><td>{time_string(old)}</td><td>{len(old)}</td></tr></table></div>
<p>Превышения 300 мс: {len(above)}/{len(cases)}. Файлы: {', '.join(above) or '—'}.</p>{performance_note}</section>
<section><h2>Программное решение и причины сомнений</h2><div class="scroll"><table><tr><th>Статус</th><th>Файлы</th><th>Номера</th></tr>{grouped_rows(statuses,STATES)}</table>
<table><tr><th>Причина или отметка</th><th>Файлы</th><th>Номера</th></tr>{grouped_rows(reasons,REASONS)}</table></div>
<p>Файл может иметь несколько причин. Касание кадра само по себе даёт статус видимой части. Достроенная граница кадра помечена отдельно. Перенос за кадр не восстанавливает невидимый текст. Неуверенный прогноз показан для диагностики.</p></section>
{contents}
<section><h2>Источники</h2><p>WiredTableRecognition UNet, RapidAI — https://github.com/RapidAI/TableStructureRec . Программа использует маску сегментации и собственное построение кривых. OpenCV, геометрическое преобразование remap — https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html .</p></section>
<script type="application/json" id="benchmark-data">{data}</script></main></body></html>"""
    output.write_text(html_text,encoding="utf8")
    print("statuses",[(key,len(indices)) for key,indices in statuses.items()])
    print("timing",len(sizes),time_string(sizes),"over 300",len(above),above)
    print("timing 23",time_string(subset))
    print("report",output.stat().st_size,flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prior-report",type=Path,
                        help="Earlier report for a separate timing comparison")
    parser.add_argument("--output",type=Path,default=REPORT)
    args = parser.parse_args()
    prior = None
    if args.prior_report:
        previous = args.prior_report.read_text(encoding="utf8")
        data = previous.split('id="benchmark-data">',1)[1].split("</script>",1)[0]
        prior = json.loads(data)
    cv2.setNumThreads(4)
    path = ROOT/"data/dataset_inventory.json"
    inventory = json.loads(path.read_text(encoding="utf8"))["images"]
    refs = {r["index"]:r for r in json.loads(REFS.read_text(encoding="utf8"))["results"]}
    old = {r["index"]:r for r in json.loads(BASELINE.read_text(encoding="utf8"))["cases"]}
    paper_model = FairScanPaper(threads=4)
    detector,segmenter = ReceiptValidator(threads=4,allow_spinning=False),model()
    fallback = LongReceiptFallback(paper_model)
    blank = np.full((250,180,3),255,np.uint8)
    detector.table(blank)
    paper_model.locate(blank)
    line_mask(segmenter,blank,512)
    warm = np.full((280,400,3),255,np.uint8)
    for x in (20,55,234,295,380):
        cv2.line(warm,(x,20),(x,260),(0,0,0),2)
    for y in (20,55,115,167,221,260):
        cv2.line(warm,(20,y),(380,y),(0,0,0),2)
    line_mask(segmenter,warm,512)
    cases,cards = [],{}
    for idx,source in active_cases(inventory):
        begin = time.perf_counter()
        image = read_image(ROOT/source["path"])
        read = elapsed(begin)
        case = solve(image,detector,segmenter,begin=begin,missing_table_fallback=fallback)
        case["index"]=idx
        case["timings_ms"]["read_decode"]=read
        case["timings_ms"]["total"]=case["timings_ms"].pop("internal_total")
        reference = extract_reference(refs[idx],image)[0] if idx in refs else []
        case["evaluation"] = evaluate_candidate(reference,case["cells"])
        baseline = old.get(idx,{})
        case["baseline_evaluation"] = evaluate_candidate(reference,baseline.get("predictions",[]))
        case["reference"] = reference
        cases.append(case)
        comparison = visual_case(image,case,reference,baseline)
        audit = ""
        if idx in (1,12,13,43):
            selected = {1:((1,1),(2,1),(3,1)),12:((2,1),),13:((4,1),),43:((1,1),(21,3))}[idx]
            pairs = [proof_pair(image,baseline.get("predictions",[]),case["cells"],idx,row,col)
                     for row,col in selected]
            case["ink_audit"] = [stats for _,stats in pairs if stats is not None]
            audit = "".join(pair for pair,_ in pairs)
            if audit:
                audit = "<h3>Увеличенные вырезы из ячеек</h3>"+audit
            if case["ink_audit"]:
                audit = ("<p>Три проблемных фрагмента текста выбраны на исходном фото вручную. "
                         "Внутри них программа сравнила долю тёмных пикселей, попавших в вырезы. "
                         "Это проверка этих фрагментов, без распознавания текста.</p>")+audit
        evaluation = case["evaluation"]
        pairs = (f"Совпало {evaluation['matched_fields']}/{evaluation['reference_fields']} сохранённых полей."
                 if evaluation else "Для этого файла сохранённые поля не использовались.")
        reasons = ", ".join(REASONS[x] for x in case["reasons"])
        diagnostic = (" · "+reasons) if reasons else ""
        if case["cells"]:
            diagnostic += f" · строк с шапкой {case['row_count']}, столбцов {case['columns']}"
        if "tile_count" in case:
            diagnostic += f" · вход UNet {case['model_resolution']} px · участков {case['tile_count']}"
        if case.get("paper"):
            diagnostic += f" · FairScan, длина / ширина {case['paper']['ratio']:.2f}"
        cards[idx]=f'<article><h2>Чек №{idx}</h2><p>{STATES[case["state"]]}{diagnostic}. Время {case["timings_ms"]["total"]:.1f} мс. {pairs}</p>{comparison}{audit}</article>'
        print(idx,case["state"],case.get("row_count"),case.get("sources"),round(case["timings_ms"]["total"]),pairs,flush=True)
    build_report(cases,cards,old,prior,args.output)


if __name__ == "__main__":
    main()
