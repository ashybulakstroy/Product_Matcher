"""CPU regression against saved product polygons and visual inspection of totals."""
import json
from pathlib import Path
import time
import cv2
import numpy as np

import sys as _sys
from pathlib import Path as _Path
_sys.path[:0] = [str(_Path(__file__).resolve().parents[1] / 'App' / 'grid')]

from benchmark_shared_printed_grid import picture
from compare_saved_successful_grids import read_image
from long_receipt_grid import FairScanPaper, LongReceiptFallback
from receipt_grid_pipeline import elapsed, model, solve, line_mask
from receipt_processing_set import active_cases
from receipt_roi_validator import ReceiptValidator

ROOT = Path(__file__).resolve().parents[1]


def preview(image, result):
    last = np.asarray(result["cells"][-result["columns"]:])
    a,b = last[0,24],last[-1,16]
    dx,dy = b-a
    transform = cv2.getAffineTransform(np.float32([a,b,a+[-dy,dx]]),
                                       np.float32([[30,100],[930,100],[30,1000]]))
    frame = cv2.warpAffine(image,transform,(960,340 if result["columns"]==6 else 220))
    row = result["total_row"]
    def draw(poly,color):
        points = np.asarray(poly)@transform[:,:2].T+transform[:,2]
        cv2.polylines(frame,[np.rint(points).astype(np.int32)],True,color,1,cv2.LINE_AA)
    for p in last:
        draw(p,(255,100,0))
    legend = "Синий — UNet с уточнением по печати, последняя строка таблицы."
    if row.get("amount"):
        draw(row["amount"],(10,5,235))
        method = "печатная рамка"
        legend += f" Красный — итог ({method}). Общая граница может перекрыть синюю."
    return picture(frame,"Нижняя часть чека",legend)


def main():
    saved = (ROOT/"reports/сгибы_чеков_уточнение_44.html").read_text("utf8")
    old = {c["index"]:c["after"] for c in json.loads(saved.split('id="benchmark-data">')[1].split('</script>')[0])}
    inventory = json.loads((ROOT/"data/dataset_inventory.json").read_text("utf8"))["images"]
    cv2.setNumThreads(4)
    paper = FairScanPaper()
    detector,segmenter = ReceiptValidator(allow_spinning=False),model()
    fallback = LongReceiptFallback(paper)
    warm = np.full((280,400,3),255,np.uint8)
    paper.locate(warm)
    detector.table(warm)
    line_mask(segmenter,warm,512)
    records,cards = [],[]
    for i,source in active_cases(inventory):
        start = time.perf_counter()
        image = read_image(ROOT/source["path"])
        read = elapsed(start)
        r = solve(image,detector,segmenter,begin=start,missing_table_fallback=fallback,refine_folds=True)
        t = r["timings_ms"]
        t["read_decode"] = read
        row = r["total_row"]
        same = old[i]["cells"]==r["cells"]
        records.append(dict(index=i,total_row=row,timings_ms=t,unchanged=same,state=r["state"]))
        desc = {"boxed_candidate":"По рамке","unsupported_layout":"Нестандартная разметка, поиск итога пропущен"}.get(row["state"],row["state"])
        cards.append(f'<article><h2>№{i} · {desc}</h2>Итог {t["total_row"]:.2f} мс · весь чек {t["internal_total"]:.1f} мс · сетка {"совпала" if same else "изменилась"}'
                     + (preview(image,r) if r["cells"] else "") + "</article>")
    times = np.array([[c["timings_ms"][k] for k in ("total_row","internal_total")] for c in records])
    summary = f'Область суммы найдена на {sum("amount" in c["total_row"] for c in records)} из {len(records)} фото. Товарные ячейки совпали с прошлым прогоном на {sum(c["unchanged"] for c in records)} фото. Свыше 300 мс — {sum(times[:,1]>300)}.'
    metrics = "".join(f"<tr><td>{label}</td><td>{np.median(v):.2f}</td><td>{np.percentile(v,95):.2f}</td><td>{max(v):.2f}</td></tr>" for label,v in zip(["Поиск итога","Весь чек"],times.T))
    print(summary,metrics,[c["index"] for c in records if c["timings_ms"]["internal_total"]>300])
    page = f"""<!doctype html><meta charset=utf-8><title>Итоги чеков</title>
    <style>body{{max-width:980px;margin:auto;font:17px system-ui;color:#163049}}article,td,th{{padding:12px;border-bottom:1px solid #ccd}}figure{{margin:12px 0}}img{{width:100%}}</style>
    <h1>Область общего итога</h1>{summary}
    <p>CPU, один проход после прогрева. Включено чтение фото, поиск таблицы, построение сетки, уточнение сгибов и поиск итога. Без OCR и отрисовки. Наличие области не подтверждает значение суммы. На №25 итог без рамки. Для этого формата поиск суммы пропущен.</p>
    <table><tr><th>Этап, мс</th><th>Медиана</th><th>P95</th><th>Максимум</th></tr>{metrics}</table>
    {''.join(cards)}<script type="application/json" id="benchmark-data">{json.dumps(records)}</script>"""
    (ROOT/"reports/receipt_totals.html").write_text(page,encoding="utf8")


if __name__ == "__main__":
    main()
