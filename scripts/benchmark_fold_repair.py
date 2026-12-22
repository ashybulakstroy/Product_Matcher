"""Paired CPU benchmark for correcting folds with the existing grid pipeline."""
import argparse
from collections import Counter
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

from benchmark_shared_printed_grid import cut_cell, evaluate_candidate, picture, time_string
from compare_saved_successful_grids import read_image
from long_receipt_grid import FairScanPaper, LongReceiptFallback
from printed_rule_grid import line_mask
from receipt_grid_pipeline import elapsed, model, solve
from receipt_processing_set import active_cases
from receipt_roi_validator import ReceiptValidator

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "reports/сгибы_чеков_бенчмарк.html"
REFERENCE_REPORT = ROOT / "reports/длинные_чеки_общий_маршрут.html"
STATES = {"candidate_supported":"проверки пройдены","not_confident":"неуверенно",
          "visible_part_only":"видимая часть"}

# Manually located marks on the printed lines in the raw photos. Each entry
# identifies the same physical separator before and after repair. The estimate
# in a small neighborhood is read from the photo alone, before model comparison.
# Coordinates are relative to the stated fixed window, not a predicted polygon.
LANDMARKS = {
    3: ((68,483), [
        ("Верх шапки", None,0,[(150,41),(260,54),(350,64),(390,66),(435,60),(530,37)]),
        ("Под шапкой", 0,1,[(150,104),(260,114),(350,123),(390,126),(435,119),(530,100)]),
        ("Под строкой 1", 1,2,[(150,168),(260,176),(350,184),(390,185),(435,177),(530,165)]),
        ("Под строкой 2", 2,3,[(150,233),(260,241),(350,246),(390,247),(435,242),(530,228)]),
    ]),
    10: ((0,382), [
        ("Разделитель над НДС",4,4,[(190,411),(280,404),(330,399),(370,394),(390,391),
                                   (422,396),(455,398),(515,405),(565,409)]),
        ("Нижняя граница НДС",5,5,[(190,469),(280,456),(330,451),(370,445),(390,444),
                                   (422,450),(455,453),(515,463),(565,470)]),
    ]),
    44: ((0,0), [
        ("Верх шапки",0,0,[(145,467),(175,471),(205,473),(220,475),(235,476),(245,477),
                           (252,477),(257,477),(260,477),(263,477),(267,477),(272,477),
                           (285,476),(300,476),(322,476),(365,473),(420,471),(460,469)]),
    ]),
}


def marked_pixels(image, index):
    origin, bands = LANDMARKS[index]
    gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY).astype(np.float32)
    output = []
    for label,before,after,points in bands:
        confirmed = []
        for dx,dy in points:
            x,y = origin[0]+dx,origin[1]+dy
            ys = np.arange(y-5,y+6)
            horizontal = gray[ys[:,None]+np.arange(-3,4),x-3:x+4].mean(axis=2)
            response = np.minimum(horizontal[:,0],horizontal[:,-1])-horizontal[:,3]
            strongest = int(np.argmax(response-.13*np.abs(ys-y)))
            if response[strongest]>=2.4:
                confirmed.append((x,int(ys[strongest])))
        output.append((label,before,after,confirmed))
    return output


def path_from_cells(result, row):
    """Return the actual cell perimeter for a selected separator, in source pixels."""
    count = result.get("row_count",0)
    if row is None or row>count or not result.get("cells"):
        return None
    columns = result["columns"]
    if row==count:
        start = (row-1)*columns
        path = [cell[16:25] for cell in result["cells"][start:start+columns]]
    else:
        start = row*columns
        path = [cell[:9] for cell in result["cells"][start:start+columns]]
    points = np.concatenate(path)
    return points[np.argsort(points[:,0])]


def deviations(result, row, landmarks):
    path = path_from_cells(result,row)
    if path is None:
        return []
    errors = [abs(float(np.interp(x,path[:,0],path[:,1]))-y) for x,y in landmarks
              if path[0,0]<=x<=path[-1,0]]
    return errors


def measure_quality(index, image, original, changed, previous=None):
    return [{"label":label,"points":points,"before":deviations(original,i0,points),
             "previous":deviations(previous,i1,points) if previous is not None else None,
             "after":deviations(changed,i1,points)}
            for label,i0,i1,points in marked_pixels(image,index)]


def visual_comparison(image, original, changed, marks, previous=None, *, zoom_top=False):
    a,b,c,d = changed["roi"]
    if zoom_top:
        d = min(d,b+110)
    views = []
    variants = [(original,(0,122,231),"До — текущая сетка UNet",
                 "<span class='old'>■ Оранжевый</span> — границы ячеек текущей сетки UNet.")]
    if previous is not None:
        variants.append((previous,(185,54,156),"Предыдущая правка сгиба",
                         "<span class='previous'>■ Фиолетовый</span> — границы ячеек предыдущей правки."))
    variants.append((changed,(25,174,0),"После — локальная правка по печатной линии",
                     "<span class='new'>■ Зелёный</span> — границы ячеек после локальной правки."))
    marks = [p for row in marks for p in row["points"]]
    for result,color,label,legend in variants:
        view = image[b:d,a:c].copy()
        for cell in result["cells"]:
            pts = np.rint(np.asarray(cell)-[a,b]).astype(np.int32)
            cv2.polylines(view,[pts],True,color,1,cv2.LINE_AA)
        for x,y in marks:
            cv2.circle(view,(x-a,y-b),2,(236,65,0),-1,cv2.LINE_AA)
        if marks:
            legend += " <span class='mark'>● Синий</span> — контрольная точка на исходной печати."
        if zoom_top:
            view = cv2.resize(view,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
        views.append(picture(view,label,legend))
    return '<div class="photos">'+''.join(views)+'</div>'


def grid_label(result):
    return (f'{result["row_count"]}×{result["columns"]}'
            if result.get("cells") else "—")


def error_label(samples):
    return f"{statistics.mean(samples):.1f} / {max(samples):.1f}" if samples else "граница отсутствует"


def report(cases, cards, output):
    detail_order = (44,3,10)
    order = lambda i: (detail_order.index(i) if i in detail_order else len(detail_order),i)
    details = sorted(cases,key=lambda c: order(c["index"]))
    touched = [c for c in cases if c["repair"]]
    adjusted = [c for c in cases if c["changed"]]
    before_times = [c["before_total"] for c in cases]
    after_times = [c["after_total"] for c in cases]
    costs = [c["after_total"]-c["before_total"] for c in cases]
    stats = Counter(c["after_state"] for c in cases)
    reference = [c for c in cases if c["reference_after"] is not None]
    table = "".join(
        f'<tr><td>{c["index"]}</td><td>{grid_label(c["before"])} → {grid_label(c["after"])}</td>'
        f'<td>{STATES[c["before_state"]]} → {STATES[c["after_state"]]}</td>'
        f'<td>{c["before_total"]:.1f} → {c["after_total"]:.1f}</td>'
        f'<td>{c["stage_ms"]:.2f}</td>'
        f'<td>{len(c["repair"].get("snapped",{}))} + {int(c["repair"].get("header_recovered",False))}</td></tr>'
        for c in details
    )
    payload = json.dumps(cases,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
    doc = f"""<!doctype html><html lang="ru"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Сгибы чеков. Бенчмарк локальной правки</title>
<style>
body{{margin:0;background:#f3f6f8;color:#13293b;font:16px/1.55 system-ui,sans-serif}}
main{{max-width:1260px;margin:auto;padding:clamp(12px,3vw,36px)}} h1,h2{{line-height:1.2}}
section,article{{background:white;border:1px solid #d6e0e5;border-radius:12px;margin:18px 0;padding:clamp(12px,2vw,22px)}}
table{{border-collapse:collapse;width:100%}}th,td{{padding:7px;border-bottom:1px solid #d6e0e5;text-align:left;vertical-align:top}}
.scroll{{overflow-x:auto}}.photos{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:16px}}
figure{{margin:0}}img{{display:block;max-width:100%;height:auto}}figcaption{{font-size:.93rem;margin:.5rem 0}}
.old{{color:#a84800}}.new{{color:#006e23}}.previous{{color:#78106e}}.mark{{color:#134cbb}}
</style></head><body><main><h1>Сгибы чеков. Бенчмарк локальной правки</h1>
<section><h2>Результат</h2>
<p>Проверено {len(cases)} активных фотографий. Поиск печатной линии включился на {len(touched)}, полигоны изменились на {len(adjusted)}. После проверки {stats["candidate_supported"]} результатов получили статус «проверки пройдены», {stats["visible_part_only"]} — «видимая часть», {stats["not_confident"]} — «неуверенно».</p>
<p>На {len(reference)} фото с сохранёнными областями число однозначно сопоставленных полей до и после составило {sum(c["reference_before"] for c in reference)} → {sum(c["reference_after"] for c in reference)}. Эти данные проверяют совпадение областей. На №3, №10 и №44 отдельно измерено расстояние до печатной линии на исходных фото.</p>
<p>Ветка использует результат существующего поиска и маску UNet. Когда у строки уже обнаружен разрыв или концы вертикальных линий указывают на пропущенную верхнюю границу, программа ищет связную тёмную линию в узкой полосе около предполагаемого положения. Поиск позволяет менять наклон на сгибе. Правка принимается при выигрыше в поддержке исходными пикселями и сохранении порядка границ.</p></section>
<section><h2>CPU и время</h2>
<p>Медиана / P90 / максимум, мс. Один прогон PicoDet, FairScan при необходимости и UNet на фото. Оба варианта строят полигоны на одних промежуточных линиях. Время «до» рассчитано из этого прогона без стадии правки и с замером исходного построения полигонов. Время «после» измерено от чтения фото до результата. Загрузка моделей, сравнение и рендер отчёта исключены. OCR не запускался.</p>
<div class="scroll"><table><tr><th>Замер</th><th>Медиана / P90 / максимум, мс</th><th>&gt;300 мс</th></tr>
<tr><td>Вся цепочка, до</td><td>{time_string(before_times)}</td><td>{sum(t>300 for t in before_times)}/{len(cases)}</td></tr>
<tr><td>Вся цепочка, после</td><td>{time_string(after_times)}</td><td>{sum(t>300 for t in after_times)}/{len(cases)}</td></tr>
<tr><td>Добавка всей цепочки на кадрах с правкой</td><td>{time_string([c["after_total"]-c["before_total"] for c in adjusted])}</td><td>—</td></tr>
<tr><td>Стадия уточнения, где включился поиск</td><td>{time_string([c["stage_ms"] for c in touched])}</td><td>—</td></tr>
<tr><td>Добавка на всех кадрах</td><td>{time_string(costs)}</td><td>—</td></tr></table></div>
</section>
{''.join(cards[i] for i in sorted(cards,key=order))}
<section><h2>Все активные файлы</h2><div class="scroll"><table><tr><th>№</th><th>Строки × столбцы</th><th>Статус</th><th>Общее время до → после, мс</th><th>Только стадия уточнения, мс</th><th>Исправлено линий + шапка</th></tr>{table}</table></div></section>
<script type="application/json" id="benchmark-data">{payload}</script></main></body></html>"""
    output.write_text(doc,encoding="utf8")
    print("statuses",dict(stats),"attempted",[c["index"] for c in touched],"changed",[c["index"] for c in adjusted])
    print("baseline",time_string(before_times),"after",time_string(after_times),
          "stage active",time_string([c["stage_ms"] for c in touched]),flush=True)


def case_card(index, image, original, changed, checks, item, previous=None):
    measurements = ""
    cell_preview = ""
    if checks:
        previous_header = "<th>Предыдущая правка, px</th>" if previous is not None else ""
        rows = ''.join(f'<tr><td>{html.escape(c["label"])}</td><td>{len(c["points"])}</td>'
                       f'<td>{error_label(c["before"])}</td>'
                       + (f'<td>{error_label(c["previous"])}</td>' if previous is not None else "")
                       + f'<td>{error_label(c["after"])}</td></tr>' for c in checks)
        measurements = (
            "<p>Контрольные точки выбраны на печати исходной фотографии. Положение каждой точки "
            "уточнено по тёмной линии в пределах ±5 пикселей от ручной отметки. "
            "Оценены только отмеченные участки. Сравнивались границы готовых полигонов ячеек.</p>"
            "<table><tr><th>Разделитель</th><th>Точек</th><th>До: среднее / макс., px</th>"
            f"{previous_header}<th>После: среднее / макс., px</th></tr>{rows}</table>"
        )
        if index==44 and previous is not None:
            measurements += (
                "<p>Предыдущая правка добавляла смещения к исходной форме и сохраняла её короткий "
                "излом между замерами. Новый контур соединяет подтверждённые координаты печатной "
                "линии. Фиолетовый контур взят из сохранённого результата предыдущего теста.</p>"
            )
    if index in (3,10):
        name_cells = {3:(1,5),10:(13,13)}
        old_index,new_index = name_cells[index]
        old_cell = cut_cell(image,original["cells"][old_index])
        new_cell = cut_cell(image,changed["cells"][new_index])
        if old_cell is not None and new_cell is not None:
            cell_preview = ('<h3>Фактический вырез поля «наименование»</h3><div class="photos">'
                            + picture(old_cell,"До — вырез по исходной сетке UNet")
                            + picture(new_cell,"После — вырез по уточнённой границе") + '</div>')
    return (f'<article><h2>Чек №{index}</h2><p>{grid_label(original)} → {grid_label(changed)}. '
            f'CPU {item["before_total"]:.1f} → {item["after_total"]:.1f} мс. '
            f'Уточнение {item["stage_ms"]:.2f} мс.</p>'
            f'{visual_comparison(image,original,changed,checks,previous,zoom_top=index==44)}'
            f'{measurements}{cell_preview}</article>')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=OUTPUT)
    parser.add_argument("--previous-fold-report",type=Path,
                        help="Optional saved fold result for an additional visual comparison")
    args = parser.parse_args()
    snapshots = REFERENCE_REPORT.read_text(encoding="utf8").split('id="benchmark-data">',1)[1]
    prior = {c["index"]:c for c in json.loads(snapshots.split('</script>',1)[0])}
    previous = {}
    if args.previous_fold_report is not None:
        stored = args.previous_fold_report.read_text(encoding="utf8").split('id="benchmark-data">',1)[1]
        previous = {c["index"]:c["after"] for c in json.loads(stored.split('</script>',1)[0])}
    inventory = json.loads((ROOT/"data/dataset_inventory.json").read_text(encoding="utf8"))["images"]
    cv2.setNumThreads(4)
    paper = FairScanPaper()
    detector,segmenter = ReceiptValidator(allow_spinning=False),model()
    fallback = LongReceiptFallback(paper)
    warm = np.full((280,400,3),255,np.uint8)
    paper.locate(warm)
    detector.table(warm)
    line_mask(segmenter,warm,512)
    cases,cards = [],{}
    for index,source in active_cases(inventory):
        begin = time.perf_counter()
        image = read_image(ROOT/source["path"])
        read = elapsed(begin)
        final = solve(image,detector,segmenter,begin=begin,missing_table_fallback=fallback,
                      compare_folds=True)
        original = final.pop("fold_baseline",None)
        changed = original is not None and original["cells"]!=final["cells"]
        if original is None:
            original = final
        timing = final["timings_ms"]
        timing["read_decode"] = read
        after = timing["internal_total"]
        extra = timing.get("fold_refinement",0)
        old_polygons = original["timings_ms"].get("polygon_and_checks",0)
        new_polygons = timing.get("polygon_and_checks",0)
        before = after-extra+old_polygons-new_polygons
        prior_repair = previous.get(index) if index in LANDMARKS else None
        checks = measure_quality(index,image,original,final,prior_repair) if index in LANDMARKS else []
        ref = prior[index].get("reference",[])
        reference_before = evaluate_candidate(ref,original["cells"]) if ref else None
        reference_after = evaluate_candidate(ref,final["cells"]) if ref else None
        item = {"index":index,"before_total":before,"after_total":after,"stage_ms":extra,
                "before_state":original["state"],"after_state":final["state"],"changed":changed,
                "repair":final.get("fold_repair",{}),"before":original,"after":final,
                "reference_before":reference_before and reference_before["matched_fields"],
                "reference_after":reference_after and reference_after["matched_fields"],"landmarks":checks}
        cases.append(item)
        if index in LANDMARKS or changed:
            cards[index] = case_card(index,image,original,final,checks,item,prior_repair)
        print(index,final["state"],"fold ms",round(extra,2),"changed",changed,flush=True)
    report(cases,cards,args.output)


if __name__ == "__main__":
    main()
