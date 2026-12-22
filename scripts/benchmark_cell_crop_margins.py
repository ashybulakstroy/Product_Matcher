"""Measure cell-crop expansion against saved successful field regions; no OCR."""
import base64, contextlib, html, io, json, math, statistics, sys, time
from pathlib import Path
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts'), str(ROOT / 'App' / 'grid')]
from receipt_roi_validator import ReceiptValidator
from wired_table_rec.main import WiredTableInput, WiredTableRecognition
from wired_table_rec.utils.utils import OrtInferSession
from benchmark_structure_candidates import tables_boxes
from compare_saved_successful_grids import extract_reference, evaluate, polygon_bbox, bbox_poly, hull

def elapsed(t): return (time.perf_counter()-t)*1000
def intersect(a,b):
    a,b=hull(a),hull(b)
    if len(a)<3 or len(b)<3: return 0.0
    return float(cv2.intersectConvexConvex(a,b)[0])
def expand(poly, pad, w, h):
    x0,y0,x1,y1=polygon_bbox(poly)
    return bbox_poly([max(0,math.floor(x0-pad)),max(0,math.floor(y0-pad)),min(w,math.ceil(x1+pad)),min(h,math.ceil(y1+pad))])
def jpg(im):
    return base64.b64encode(cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,80])[1]).decode('ascii')
def stats(values):
    return [round(float(statistics.median(values)),2),round(float(np.percentile(values,90)),2),round(float(max(values)),2)]
def main():
    cv2.setNumThreads(4)
    inventory=json.loads((ROOT/'data/dataset_inventory.json').read_text(encoding='utf8'))['images']
    refs=json.loads((ROOT/'reports/успешные_результаты_18_индекс.json').read_text(encoding='utf8'))['results']
    det=ReceiptValidator(threads=4)
    engine=WiredTableRecognition(WiredTableInput(model_type='unet',model_path=ROOT/'models/unet.onnx',use_cuda=False,device='cpu'))
    engine.table_structure.session=OrtInferSession({'model_path':str(ROOT/'models/unet.onnx'),'use_cuda':False,'intra_op_num_threads':4,'inter_op_num_threads':1})
    engine.table_structure.inp_width=engine.table_structure.inp_height=512
    blank=np.full((240,180,3),255,np.uint8);det.table(blank)
    try:
        with contextlib.redirect_stderr(io.StringIO()): engine(blank,need_ocr=False)
    except Exception: pass
    cases=[]; cards=[]
    for item in refs:
        idx=item['index']; t0=time.perf_counter(); t=time.perf_counter()
        im=cv2.imdecode(np.fromfile(str(ROOT/inventory[idx]['path']),np.uint8),1); read=elapsed(t); h,w=im.shape[:2]
        t=time.perf_counter(); boxes=det.table(im); detection=elapsed(t); pred=[]; model=0.; roi=None
        if len(boxes)==1:
            b=boxes[0]['xyxy']; p=max(26,round(.04*(b[2]-b[0])))
            roi=[max(0,math.floor(b[0]-p)),max(0,math.floor(b[1]-p)),min(w,math.ceil(b[2]+p)),min(h,math.ceil(b[3]+p))]; x0,y0,x1,y1=roi
            t=time.perf_counter()
            with contextlib.redirect_stderr(io.StringIO()): result=engine(im[y0:y1,x0:x1],need_ocr=False)
            pred=tables_boxes(result.cell_bboxes,(x0,y0)); model=elapsed(t)
        crops={}; crop_times={}
        for pad in (0,4,8):
            t=time.perf_counter(); crops[pad]=[expand(p,pad,w,h) for p in pred]; crop_times[pad]=elapsed(t)
        total=elapsed(t0)-sum(crop_times.values())
        reference,rot,err=extract_reference(item,im); ev=evaluate(reference,pred)
        x0,y0,x1,y1=ev['reference_window']
        selected=[j for j,p in enumerate(pred) if x0<=(polygon_bbox(p)[0]+polygon_bbox(p)[2])/2<=x1 and y0<=(polygon_bbox(p)[1]+polygon_bbox(p)[3])/2<=y1]
        pairs=[(i,selected[j]) for i,j,_ in ev['pairs']]
        results={}
        for pad in (0,4,8):
            covered=0; neighbor=0; bad=[]
            for i,j in pairs:
                a=reference[i]['poly']; crop=crops[pad][j]; area=abs(cv2.contourArea(hull(a)))
                coverage=intersect(a,crop)/area if area else 0
                covered+=coverage>=.99
                touches=any(intersect(r['poly'],crop)/max(abs(cv2.contourArea(hull(r['poly']))),1)>=.05 for k,r in enumerate(reference) if k!=i)
                neighbor+=touches
                if coverage<.99: bad.append((coverage,i,j))
            results[str(pad)]={'covered':covered,'neighbor_ge_5pct':neighbor,'bad':len(bad)}
        vis=im.copy()
        for r in reference: cv2.polylines(vis,[np.rint(r['poly']).astype(np.int32)],True,(0,200,0),2,cv2.LINE_AA)
        for p in pred: cv2.polylines(vis,[np.rint(p).astype(np.int32)],True,(255,0,255),2,cv2.LINE_AA)
        for p in crops[4]: cv2.polylines(vis,[np.rint(p).astype(np.int32)],True,(255,200,0),2,cv2.LINE_AA)
        scale=min(1,1100/max(h,w)); vis=cv2.resize(vis,None,fx=scale,fy=scale) if scale<1 else vis
        image=jpg(vis)
        case={'index':idx,'reference_count':len(reference),'matched':len(pairs),'predicted':len(pred),'unmatched_in_window':ev['unmatched_predictions_in_window'],'timings_ms':{'read':read,'picodet':detection,'unet_map':model,'base':total,'crop':crop_times},'results':results,'predictions':pred,'roi':roi,'reference':reference,'orientation':rot}
        cases.append(case)
        detail=''.join(f'<tr><td>{pad} пикс.</td><td>{results[str(pad)]["covered"]}/{len(reference)}</td><td>{results[str(pad)]["neighbor_ge_5pct"]}/{len(pairs)}</td><td>{crop_times[pad]:.2f}</td></tr>' for pad in (0,4,8))
        cards.append(f'<article><h2>Чек №{idx}</h2><p>Сопоставлено {len(pairs)}/{len(reference)} сохранённых полей; несопоставленных прогнозов в области полей: {ev["unmatched_predictions_in_window"]}. Полный замер с подготовкой варианта 4 пикс.: {total+crop_times[4]:.1f} мс.</p><table><tr><th>Запас</th><th>Покрытие ≥99% сохранённой области</th><th>Пересечение с соседней областью ≥5%</th><th>Подготовка, мс</th></tr>{detail}</table><img src="data:image/jpeg;base64,{image}" alt="Сравнение границ чека {idx}"><p><b>Легенда:</b> <span style="color:green">■ зелёный</span> — сохранённые поля успешного результата проекта №18; <span style="color:#cf00cf">■ фиолетовый</span> — исходные ячейки UNet 512; <span style="color:#008eaa">■ голубой</span> — прямоугольники вырезания UNet с запасом 4 пикселя. Линии могут перекрывать друг друга.</p></article>')
        print(idx, len(pairs),len(reference),round(total+crop_times[4],1), flush=True)
    summary={}
    nref=sum(c['reference_count'] for c in cases); npair=sum(c['matched'] for c in cases)
    for pad in (0,4,8):
        totals=[c['timings_ms']['base']+c['timings_ms']['crop'][pad] for c in cases]
        summary[str(pad)]={'reference':nref,'matched':npair,'covered':sum(c['results'][str(pad)]['covered'] for c in cases),'neighbor':sum(c['results'][str(pad)]['neighbor_ge_5pct'] for c in cases),'total_ms_median_p90_max':stats(totals),'crop_ms_median_p90_max':stats([c['timings_ms']['crop'][pad] for c in cases]),'over_300':sum(t>300 for t in totals)}
    out={'summary':summary,'cases':cases}; (ROOT/'reports/проверка_обрезания_ячеек_данные.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
    ordered=sorted((0,4,8),key=lambda p:(-summary[str(p)]['covered'],summary[str(p)]['neighbor']))
    rows=''.join(f'<tr><td>{p} пикс.</td><td>{summary[str(p)]["covered"]}/{nref} ({100*summary[str(p)]["covered"]/nref:.1f}%)</td><td>{summary[str(p)]["neighbor"]}/{npair}</td><td>{summary[str(p)]["crop_ms_median_p90_max"]}</td><td>{summary[str(p)]["total_ms_median_p90_max"]}</td><td>{summary[str(p)]["over_300"]}/{len(cases)}</td></tr>' for p in ordered)
    doc=f'''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Проверка обрезания ячеек</title><style>body{{font:16px/1.45 system-ui;background:#eef2f5;color:#172432}}main{{max-width:1300px;margin:auto}}section,article{{background:white;padding:20px;margin:15px 0;border-radius:8px}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #aaa;padding:6px;text-align:left}}img{{max-width:100%}}</style><main><h1>Проверка обрезания областей ячеек</h1><section><p><b>Вывод:</b> фиксированный запас может вернуть часть сохранённых областей, но одновременно захватывает соседние области. Эти данные не подтверждают сохранность букв и не дают основания считать вариант готовым к применению. Нужно независимо разметить символы и проверить отсутствие пересечений, пропусков и лишних ячеек.</p><table><tr><th>Запас к границе</th><th>Покрыто ≥99% поля из всех</th><th>Затронут сосед ≥5% его площади / сопоставлено</th><th>Подготовка: медиана / P90 / макс., мс</th><th>Цепочка: медиана / P90 / макс., мс</th><th>Более 300 мс</th></tr>{rows}</table><p>Полей сопоставлено {npair}/{nref}; несопоставленные считаются непокрытыми. Совпадение — однозначное сопоставление по IoU ≥0,5 исходных рамок, без повторного выбора при расширении. Оценка покрытия = площадь пересечения с сохранённой областью / площадь этой области. Пересечение соседа не доказывает захват текста, как и покрытие области не доказывает сохранность символов. Сохранённые области не являются точной разметкой букв; шапка, итог и неразмеченные соседи исключены.</p><p>23 файла с успешными результатами; №0 и №23 — один снимок с разной ориентацией. Обрезанные кадром чеки без успешной сохранённой разметки не входят в выборку. Данные и код проекта №18 не выполнялись; использованы лишь сохранённые результаты. Одна обработка каждого файла после синтетического прогрева. Время включает чтение, PicoDet, UNet и подготовку прямоугольников одного варианта; загрузка моделей, внешнее выпрямление, проверка качества, фактическое копирование и выдача изображений не включены. Жёсткий лимит 300 мс не реализован.</p></section>{''.join(cards)}</main></html>'''
    (ROOT/'reports/проверка_обрезания_ячеек.html').write_text(doc,encoding='utf8')
    print(json.dumps(summary,ensure_ascii=False),flush=True)
if __name__=='__main__': main()
