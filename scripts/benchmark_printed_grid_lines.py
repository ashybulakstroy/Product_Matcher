"""Offline benchmark of OpenCV printed-rule extraction on receipt photographs.

References are saved field regions, not printed-line ground truth. No OCR or
project-18 code is executed. Timings exclude scoring and report generation.
"""
import base64, html, json, math, statistics, sys, time
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'App'/'grid')]
from receipt_roi_validator import ReceiptValidator
from compare_saved_successful_grids import extract_reference,evaluate

def ms(t): return (time.perf_counter()-t)*1000
def get_grid(im, method):
    h0,w0=im.shape[:2]; scale=min(1.,1200/max(h0,w0)); w=max(1,round(w0*scale)); h=max(1,round(h0*scale))
    small=cv2.resize(im,(w,h),interpolation=cv2.INTER_AREA) if scale<1 else im
    gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY)
    binary=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,21,12)
    if method=='morph':
        horizontal=cv2.morphologyEx(binary,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(max(12,w//35),1)))
        vertical=cv2.morphologyEx(binary,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_RECT,(1,max(12,h//55))))
        mask=cv2.bitwise_or(horizontal,vertical)
    else:
        edges=cv2.Canny(gray,60,160)
        segments=cv2.HoughLinesP(edges,1,np.pi/180,threshold=max(15,min(w,h)//35),minLineLength=max(12,min(w,h)//25),maxLineGap=max(4,min(w,h)//90))
        mask=np.zeros((h,w),np.uint8)
        if segments is not None:
            for x0,y0,x1,y1 in segments.reshape(-1,4):
                dx,dy=abs(int(x1)-int(x0)),abs(int(y1)-int(y0))
                if dx>=4*dy or dy>=4*dx: cv2.line(mask,(x0,y0),(x1,y1),255,2)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,cv2.getStructuringElement(cv2.MORPH_RECT,(3,3)))
    # Enclosed white interiors are individual candidate cells; open or cropped
    # borders are intentionally not invented in this baseline experiment.
    n,labels,stats,_=cv2.connectedComponentsWithStats(cv2.bitwise_not(mask),8)
    cells=[]
    for x,y,cw,ch,area in stats[1:]:
        if x<=0 or y<=0 or x+cw>=w or y+ch>=h: continue
        if cw<8 or ch<7 or area<90 or cw>w*.85 or ch>h*.5: continue
        cells.append([[x/scale,y/scale],[(x+cw)/scale,y/scale],[(x+cw)/scale,(y+ch)/scale],[x/scale,(y+ch)/scale]])
    return cells,mask,scale

def enc(im): return base64.b64encode(cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,79])[1]).decode()
def main():
    cv2.setNumThreads(4); inventory=json.loads((ROOT/'data/dataset_inventory.json').read_text(encoding='utf8'))['images']; refs=json.loads((ROOT/'reports/успешные_результаты_18_индекс.json').read_text(encoding='utf8'))['results']
    detector=ReceiptValidator(threads=4); detector.table(np.full((240,180,3),255,np.uint8))
    names={'morph':'OpenCV: морфология','hough':'OpenCV: HoughLinesP'}; cases=[]; cards=[]
    for item in refs:
        idx=item['index']; begin=time.perf_counter(); t=time.perf_counter(); im=cv2.imdecode(np.fromfile(str(ROOT/inventory[idx]['path']),np.uint8),1); read=ms(t)
        t=time.perf_counter(); boxes=detector.table(im); detect=ms(t); h,w=im.shape[:2]; roi=None
        if len(boxes)==1:
            b=boxes[0]['xyxy']; pad=max(26,round(.04*(b[2]-b[0]))); roi=[max(0,math.floor(b[0]-pad)),max(0,math.floor(b[1]-pad)),min(w,math.ceil(b[2]+pad)),min(h,math.ceil(b[3]+pad))]
        ref,rotation,error=extract_reference(item,im); outcomes={}; figures=[]
        for key,name in names.items():
            preds=[]; t=time.perf_counter(); mask=None
            if roi:
                x0,y0,x1,y1=roi; raw,mask,scale=get_grid(im[y0:y1,x0:x1],key)
                preds=[[[x+x0,y+y0] for x,y in cell] for cell in raw]
            process=ms(t); ev=evaluate(ref,preds)
            outcomes[key]={'timing_ms':process,'chain_ms':read+detect+process,'evaluation':ev,'cells':preds}
            vis=im.copy()
            for cell in ref: cv2.polylines(vis,[np.rint(cell['poly']).astype(np.int32)],True,(0,190,0),2,cv2.LINE_AA)
            for p in preds: cv2.polylines(vis,[np.rint(p).astype(np.int32)],True,(255,0,255),2,cv2.LINE_AA)
            if roi:
                x0,y0,x1,y1=roi; margin=max(20,round((x1-x0)*.05)); vis=vis[max(0,y0-margin):min(h,y1+margin),max(0,x0-margin):min(w,x1+margin)]
            sh,sw=vis.shape[:2]; factor=min(1,1300/max(sh,sw)); vis=cv2.resize(vis,None,fx=factor,fy=factor) if factor<1 else vis
            figures.append(f'<div><h3>{name}</h3><img loading="lazy" src="data:image/jpeg;base64,{enc(vis)}"><p>Легенда: <span style="color:green">■ зелёный</span> — сохранённые области полей проекта №18; <span style="color:#bc00bc">■ фиолетовый</span> — кандидаты ячеек {name}. Линии могут перекрываться. Незамкнутые границы алгоритм не достраивает.</p></div>')
        cases.append({'index':idx,'read_ms':read,'picodet_ms':detect,'roi':roi,'reference':ref,'orientation':rotation,'results':outcomes})
        cards.append(f'<article><h2>Чек №{idx}</h2><p>Сохранённых полей: {len(ref)}. Время чтения и PicoDet: {read+detect:.1f} мс. Морфология: {outcomes["morph"]["evaluation"]["matched_fields"]}/{len(ref)}, {outcomes["morph"]["timing_ms"]:.1f} мс; Хаф: {outcomes["hough"]["evaluation"]["matched_fields"]}/{len(ref)}, {outcomes["hough"]["timing_ms"]:.1f} мс. Несопоставленные прогнозы внутри области полей: {outcomes["morph"]["evaluation"]["unmatched_predictions_in_window"]} / {outcomes["hough"]["evaluation"]["unmatched_predictions_in_window"]}.</p><div class="figs">{"".join(figures)}</div></article>')
        print(idx,[(k,outcomes[k]['evaluation']['matched_fields'],round(outcomes[k]['timing_ms'],1)) for k in names],flush=True)
    sums={}
    for key in names:
        es=[c['results'][key] for c in cases]; times=[e['chain_ms'] for e in es]; st=[e['timing_ms'] for e in es]
        sums[key]={'matched':sum(e['evaluation']['matched_fields'] for e in es),'reference':sum(e['evaluation']['reference_fields'] for e in es),'rows_complete':sum(e['evaluation']['rows_all_fields_matched'] for e in es),'rows':sum(e['evaluation']['rows_total'] for e in es),'unmatched_predictions':sum(e['evaluation']['unmatched_predictions_in_window'] for e in es),'stage_median_ms':statistics.median(st),'chain_median_ms':statistics.median(times),'chain_p90_ms':float(np.percentile(times,90)),'chain_max_ms':max(times),'over_300':sum(t>300 for t in times)}
    data={'method':'One run per file after detector warmup; no OCR; OpenCV CPU 4 threads; connected components of inverse detected printed lines; field proxy IoU>=0.5 maximum one-to-one matching.','cases':cases,'summary':sums}; (ROOT/'reports/линии_таблицы_эксперимент_данные.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
    rows=''.join(f'<tr><td>{names[k]}</td><td>{sums[k]["matched"]}/{sums[k]["reference"]}</td><td>{sums[k]["rows_complete"]}/{sums[k]["rows"]}</td><td>{sums[k]["unmatched_predictions"]}</td><td>{sums[k]["stage_median_ms"]:.1f}</td><td>{sums[k]["chain_median_ms"]:.1f} / {sums[k]["chain_p90_ms"]:.1f} / {sums[k]["chain_max_ms"]:.1f}</td><td>{sums[k]["over_300"]}/{len(cases)}</td></tr>' for k in sorted(names,key=lambda k:-sums[k]['matched']))
    doc=f'''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Печатные границы товарной таблицы</title><style>body{{font:16px/1.45 system-ui;background:#edf1f5;color:#172432}}main{{max-width:1500px;margin:auto}}section,article{{background:#fff;padding:20px;margin:15px 0;border-radius:8px}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #aab;padding:7px;text-align:left}}img{{max-width:100%}}.figs{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}@media(max-width:800px){{.figs{{grid-template-columns:1fr}}}}</style><main><h1>Построение сетки по печатным линиям</h1><section><p>Оба варианта — экспериментальные классические алгоритмы, не обученные модели. Они выделяют линии, затем ищут замкнутые области между ними. Незамкнутые и обрезанные кадром границы не восстанавливаются, поэтому это не готовое решение. Итоги ниже упорядочены по количеству сопоставленных полей; это не оценка сохранности букв.</p><table><tr><th>Алгоритм</th><th>Совпало полей</th><th>Строк с 4 полями</th><th>Лишние кандидаты в области полей</th><th>Медиана этапа, мс</th><th>Чтение + PicoDet + этап: медиана / P90 / макс., мс</th><th>&gt;300 мс</th></tr>{rows}</table><p>Методика: 23 файла, по одному прогону; четыре потока OpenCV, CPU, один и тот же ROI PicoDet для обоих методов. №0 и №23 — один и тот же снимок с разной ориентацией. 440 сохранённых полей успешных результатов проекта №18 — приблизительный ориентир, не разметка печатных линий или символов. Совпадение — однозначная пара IoU ≥0,5; шапка, итог и непроконтролированные поля не входят в метрику. Время загрузки, отдельного выпрямления, проверки качества, выдачи и OCR не входит. Распознавание не запускалось; код проекта №18 не использовался. Проверка границ символов и длинных/обрезанных чеков ещё необходима.</p><p>Источники подходов: OpenCV «Extract horizontal and vertical lines by using morphological operations» — https://docs.opencv.org/4.x/dd/dd7/tutorial_morph_lines_detection.html ; OpenCV «Hough Line Transform» — https://docs.opencv.org/4.x/d9/db0/tutorial_hough_lines.html . Реализации в этом эксперименте самостоятельные, настройки подбирались только как начальные; не представляют готовые системы из документации. Ранее проверенная нейросеть WiredTableRecognition UNet: https://github.com/RapidAI/TableStructureRec .</p></section>{''.join(cards)}</main></html>'''
    prior='<p><b>Ориентир из предыдущего отдельного прогона:</b> UNet 512 сопоставил 436 из 440 сохранённых полей, медиана чтения + PicoDet + UNet + подготовка областей — 198,4 мс, максимум 315,9 мс. Прогоны проведены отдельно и зависят от нагрузки; IoU ≥0,5 не подтверждает сохранность текста. На №1 границы UNet пересекали текст, на №43 обнаружены лишние области справа. Нельзя считать UNet готовым решением только по этому числу.</p><p>Ручной просмотр нового прогона: на №1 часть границ проходит через строки текста; на №43 морфология обнаруживает часть печатных ячеек, но пропускает другие. Предсказанные области — прямоугольники, ограничивающие замкнутые компоненты, а не точная трассировка наклонных границ; прямоугольники могут срезать содержимое. Чеки без успешной сохранённой разметки, включая некоторые обрезанные кадром, в эту оценку не вошли.</p>'
    doc=doc.replace('</section><article>',prior+'</section><article>',1)
    (ROOT/'reports/печатные_границы_эксперимент.html').write_text(doc,encoding='utf8'); print(json.dumps(sums,ensure_ascii=False),flush=True)
if __name__=='__main__': main()
