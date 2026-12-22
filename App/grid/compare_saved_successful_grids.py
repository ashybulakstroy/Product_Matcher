"""Compare model outputs with saved successful project-18 field coordinates.

Only reads data files. Does not import or execute project-18 code or OCR.
Field crops are a proxy for cells, not independent ground-truth printed rules.
"""
import base64,collections,html,json,os,statistics
from pathlib import Path
import cv2,numpy as np
from scipy.optimize import linear_sum_assignment

ROOT=Path(__file__).resolve().parent.parent.parent
REFS=ROOT/'reports/успешные_результаты_18_индекс.json'
OUT=ROOT/'reports/сравнение_с_успешными_сетками_данные.json'
REPORT=ROOT/'reports/сравнение_с_успешными_сетками_18.html'
TMP=Path(os.environ['TEMP'])/'grid_compare_project18'
MODELS=['Table Transformer v1.1 INT8','SLANet-plus','SLANet-ZH','SLANet-EN','UNet','Cycle-CenterNet']
FIELDS=['number','name','quantity','price']

def read_image(p):return cv2.imdecode(np.fromfile(str(p),np.uint8),1)
def polygon_bbox(p):
 a=np.asarray(p,float);return [float(a[:,0].min()),float(a[:,1].min()),float(a[:,0].max()),float(a[:,1].max())]
def hull(p):
 a=np.asarray(p,np.float32).reshape(-1,2)
 return cv2.convexHull(a).reshape(-1,2) if len(a)>=3 else np.empty((0,2),np.float32)
def iou(a,b):
 a=hull(a);b=hull(b)
 if len(a)<3 or len(b)<3:return 0.0
 aa=abs(cv2.contourArea(a));bb=abs(cv2.contourArea(b))
 if aa<1 or bb<1:return 0.0
 inter,_=cv2.intersectConvexConvex(a,b)
 return float(inter/max(aa+bb-inter,1e-9))
def bbox_poly(box):
 x0,y0,x1,y1=box
 return [[x0,y0],[x1,y0],[x1,y1],[x0,y1]] if x1>x0 and y1>y0 else []

def map_image_rotation(original,ref):
 options=[('identity',original),('cw',cv2.rotate(original,cv2.ROTATE_90_CLOCKWISE)),('ccw',cv2.rotate(original,cv2.ROTATE_90_COUNTERCLOCKWISE)),('180',cv2.rotate(original,cv2.ROTATE_180))]
 a=cv2.resize(ref,(160,160)).astype(np.float32)
 matches=[]
 for name,b in options:
  if b.shape==ref.shape:matches.append((float(np.mean(np.abs(a-cv2.resize(b,(160,160)).astype(np.float32)))),name))
 if not matches:raise ValueError('original dimensions do not match any 90-degree rotation')
 error,name=min(matches)
 if error>2:raise ValueError('matching SHA, but saved original could not be aligned: '+str(error))
 return name,error

def invert_rotation(p,rotation,w,h):
 x,y=float(p[0]),float(p[1])
 if rotation=='identity':return [x,y]
 if rotation=='ccw':return [w-1-y,x]
 if rotation=='cw':return [y,h-1-x]
 return [w-1-x,h-1-y]

def extract_reference(item,original):
 d=json.loads(Path(item['receipt']).read_text(encoding='utf8'));ref=read_image(item['original']);rotation,error=map_image_rotation(original,ref)
 maps=np.load(item['map'],allow_pickle=False);mx,my=maps['map_x'],maps['map_y'];mh,mw=mx.shape;h,w=original.shape[:2];cells=[]
 for row_i,row in enumerate(d.get('rows',[])):
  if row.get('kind') not in ('product','tax'):continue
  for name in FIELDS:
   cell=row.get('cells',{}).get(name,{})
   pts=cell.get('source_bbox') or []
   if len(pts)!=4:
    box=cell.get('bbox')
    if not box or len(box)!=4:continue
    pts=[]
    for x,y in bbox_poly(box):
     x=int(np.clip(round(x),0,mw-1));y=int(np.clip(round(y),0,mh-1));pts.append([float(mx[y,x]),float(my[y,x])])
   points=[invert_rotation(p,rotation,w,h) for p in pts]
   if abs(cv2.contourArea(hull(points)))<1:continue
   cells.append({'row':row_i,'field':name,'kind':row.get('kind'),'poly':points})
 return cells,rotation,error

def predicted_cells(r,roi,shape,name):
 h,w=shape[:2]
 if r.get('status')!='returned':return []
 if name!='Table Transformer v1.1 INT8':return [np.asarray(x,float).tolist() for x in r.get('cells',[]) if len(x)>=3]
 x0,y0,_,_=roi;rows=[z['bbox'] for z in r.get('objects',[]) if z['class']=='row'];cols=[z['bbox'] for z in r.get('objects',[]) if z['class']=='column'];out=[]
 for a in rows:
  for b in cols:
   box=[max(a[0],b[0])+x0,max(a[1],b[1])+y0,min(a[2],b[2])+x0,min(a[3],b[3])+y0]
   box=[max(0,min(w-1,box[0])),max(0,min(h-1,box[1])),max(0,min(w-1,box[2])),max(0,min(h-1,box[3]))]
   p=bbox_poly(box)
   if p:out.append(p)
 return out

def evaluate(refs,preds):
 if not refs:return {'error':'no reference cells'}
 # Ignore predictions centered outside the bounding region of annotated product/tax cells:
 # headers and totals do not have corresponding field annotations.
 allpts=np.asarray([p for r in refs for p in r['poly']]);x0,y0=allpts.min(axis=0);x1,y1=allpts.max(axis=0)
 selected=[]
 for p in preds:
  box=polygon_bbox(p);cx=(box[0]+box[2])/2;cy=(box[1]+box[3])/2
  if x0<=cx<=x1 and y0<=cy<=y1:selected.append(p)
 matrix=np.zeros((len(refs),len(selected)),np.float32)
 for i,a in enumerate(refs):
  for j,b in enumerate(selected):matrix[i,j]=iou(a['poly'],b)
 pairs=[]
 if matrix.size:
  # Prefer the largest number of valid matches first, then their summed IoU.
  weight=(matrix>=.5).astype(np.float32)*(min(matrix.shape)+1)+matrix
  rr,cc=linear_sum_assignment(-weight)
  pairs=[(int(i),int(j),float(matrix[i,j])) for i,j in zip(rr,cc) if matrix[i,j]>=.5]
 matched={i for i,j,v in pairs};counts={name:{'matched':sum(i in matched and r['field']==name for i,r in enumerate(refs)),'total':sum(r['field']==name for r in refs)} for name in FIELDS}
 groups=collections.defaultdict(list)
 for i,r in enumerate(refs):groups[r['row']].append(i)
 return {'reference_fields':len(refs),'matched_fields':len(pairs),'prediction_count_all':len(preds),'predictions_in_reference_window':len(selected),
         'unmatched_predictions_in_window':len(selected)-len(pairs),'matched_by_field':counts,
         'rows_all_fields_matched':sum(all(i in matched for i in ids) and len(ids)==4 for ids in groups.values()),'rows_total':len(groups),
         'pairs':pairs,'reference_window':[float(x0),float(y0),float(x1),float(y1)]}

def main():
 TMP.mkdir(exist_ok=True);inv=json.loads((ROOT/'data/dataset_inventory.json').read_text(encoding='utf8'))['images']
 refs=json.loads(REFS.read_text(encoding='utf8'))['results'];old=json.loads((ROOT/'reports/модели_структуры_данные.json').read_text(encoding='utf8'));new=json.loads((ROOT/'reports/модели_дополнительные_эталонные_чеки.json').read_text(encoding='utf8'))
 results={x['index']:x for x in old['images'] if x['index'] in {r['index'] for r in refs}};results.update({x['index']:x for x in new['images']})
 allrows=[]
 for entry in refs:
  i=entry['index'];image=read_image(ROOT/inv[i]['path']);reference,rotation,error=extract_reference(entry,image);m=results.get(i)
  row={'index':i,'reference_job':entry['job'],'successful_duplicate_runs':entry['matching_successful_runs'],'rotation_of_source_to_saved_reference':rotation,'alignment_error':error,'reference':reference,'models':{}}
  for name in MODELS:
   result=(m or {}).get('results',{}).get(name,{'status':'not_run'});pred=predicted_cells(result,(m or {}).get('roi',[0,0,0,0]),image.shape,name)
   ev=evaluate(reference,pred);ev.update(status=result.get('status'),model_ms=result.get('ms'),pico_ms=(m or {}).get('pico_ms'))
   row['models'][name]=ev
   vis=image.copy()
   for p in pred:cv2.polylines(vis,[np.rint(p).astype(np.int32)],True,(255,0,255),2,cv2.LINE_AA)
   for p in reference:cv2.polylines(vis,[np.rint(p['poly']).astype(np.int32)],True,(0,200,0),2,cv2.LINE_AA)
   cv2.imencode('.jpg',vis,[cv2.IMWRITE_JPEG_QUALITY,83])[1].tofile(str(TMP/f'{i}_{MODELS.index(name)}.jpg'))
  allrows.append(row);print(i,len(reference),rotation,flush=True)
 output={'criteria':json.loads(REFS.read_text(encoding='utf8'))['criteria'],
  'method':'IoU >= 0.5, maximum-cardinality one-to-one Hungarian matching, then maximum summed IoU, of predicted cells against project-18 product/tax field crop polygons; no OCR execution. TATR cells = intersection of row and column rectangles. Predictions centered outside reference bounding window excluded from false positives.',
  'limitation':'Successful recognition does not prove pixel-exact grid boundaries. Header and total are not annotated here; not complete table coverage. Retained crop-box proxies may include padding or be inferred; rotation aligned by image content.', 'cases':allrows}
 OUT.write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf8');build_report(output)

def build_report(data):
 cases=data['cases'];agg={}
 for name in MODELS:
  entries=[x['models'][name] for x in cases];tp=sum(x.get('matched_fields',0) for x in entries);ref=sum(x.get('reference_fields',0) for x in entries);fp=sum(x.get('unmatched_predictions_in_window',0) for x in entries);rt=sum(x.get('rows_total',0) for x in entries);rm=sum(x.get('rows_all_fields_matched',0) for x in entries);tim=[x['model_ms']+x['pico_ms'] for x in entries if x.get('model_ms') is not None and x.get('pico_ms') is not None]
  agg[name]={'matched':tp,'reference':ref,'recall':tp/ref if ref else 0,'unmatched_pred':fp,'rows':rm,'rows_total':rt,'all_fields':sum(x.get('matched_fields',0)==x.get('reference_fields',-1) and x.get('reference_fields',0)>0 for x in entries),'median_ms':statistics.median(tim) if tim else None,'p90_ms':float(np.percentile(tim,90)) if tim else None,'max_ms':max(tim) if tim else None,'over_300':sum(t>300 for t in tim),'timing_n':len(tim)}
 ordered=sorted(MODELS,key=lambda x:(-agg[x]['recall'],agg[x]['median_ms'] or float('inf')))
 esc=lambda x:html.escape(str(x));pct=lambda a,b:f'{100*a/b:.1f}%' if b else '—'
 rows=''.join(f"<tr><td>{esc(n)}</td><td>{agg[n]['matched']}/{agg[n]['reference']} ({pct(agg[n]['matched'],agg[n]['reference'])})</td><td>{agg[n]['rows']}/{agg[n]['rows_total']} ({pct(agg[n]['rows'],agg[n]['rows_total'])})</td><td>{agg[n]['all_fields']}/{len(cases)}</td><td>{agg[n]['unmatched_pred']}</td><td>{agg[n]['median_ms']:.1f} / {agg[n]['p90_ms']:.1f} / {agg[n]['max_ms']:.1f}; &gt;300: {agg[n]['over_300']}/{agg[n]['timing_n']}</td></tr>" for n in ordered)
 cards=[]
 for x in cases:
  i=x['index'];figs=[];case_rows=[]
  for name in ordered:
   e=x['models'][name];img=base64.b64encode((TMP/f'{i}_{MODELS.index(name)}.jpg').read_bytes()).decode('ascii');by=e.get('matched_by_field',{})
   details=', '.join(f'{f}: {by[f]["matched"]}/{by[f]["total"]}' for f in FIELDS if f in by)
   speed='—' if e.get('model_ms') is None or e.get('pico_ms') is None else f"{e['model_ms']+e['pico_ms']:.1f}"
   case_rows.append(f'<tr><td>{esc(name)}</td><td>{e.get("matched_fields",0)}/{e.get("reference_fields",0)}</td><td>{e.get("rows_all_fields_matched",0)}/{e.get("rows_total",0)}</td><td>{e.get("unmatched_predictions_in_window",0)}</td><td>{esc(details)}</td><td>{speed}</td></tr>')
   figs.append(f'''<div><h4>{esc(name)}</h4><img loading="lazy" src="data:image/jpeg;base64,{img}" alt="Чек {i}, {esc(name)}"><p><span class="green">■</span> Сохранённые поля успешного результата проекта №18, перенесённые на исходное фото. <span class="purple">■</span> {esc(name)}: прогноз ячеек; для Table Transformer ячейки получены пересечением прямоугольников строк и столбцов. Цвета могут перекрываться.</p></div>''')
  cards.append(f'''<article><h2>Чек №{i}</h2><p>Сохранённый успешный результат: {esc(x['reference_job'])}; совпадений успешных запусков этого же снимка {x['successful_duplicate_runs']}. Выравнивание ориентации: {x['rotation_of_source_to_saved_reference']}, ошибка {x['alignment_error']:.3f}.</p><table><tr><th>Модель</th><th>Поля совпали</th><th>Строки полностью</th><th>Лишние кандидаты в области</th><th>Поля по столбцам</th><th>мс</th></tr>{''.join(case_rows)}</table><div class="figs">{''.join(figs)}</div></article>''')
 doc=f'''<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Сравнение с успешными сетками</title><style>body{{font:15px/1.45 system-ui;background:#f4f6f9;color:#182334;margin:0}}main{{max-width:1600px;margin:auto;padding:24px}}section,article{{background:#fff;border:1px solid #d9e0e9;border-radius:10px;padding:18px;margin:16px 0}}table{{border-collapse:collapse;width:100%}}td,th{{border:1px solid #d9e0e9;padding:7px;text-align:left;vertical-align:top}}.figs{{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}}img{{max-width:100%;max-height:1000px}}.green{{color:#00a500}}.purple{{color:#cb00cb}}@media(max-width:850px){{.figs{{grid-template-columns:1fr}}}}</style></head><body><main><h1>Сравнение с успешными результатами проекта №18</h1><section><h2>Результаты по сохранённым полям</h2><p>Сравниваются {len(cases)} разных файлов: только сохранённые задания со status=ok, math_match=true, ocr_validation_status=consistent и без запроса ручной проверки. Среди них №0 и №23 — один снимок в разной ориентации, поэтому файлы не полностью независимы. Совпадение фото установлено по SHA-256 исходного файла; если успешных результатов несколько, выбран последний по времени изменения. В проекте №18 ничего не запускалось и не менялось.</p><p><b>Значение метрик:</b> поля — четыре сохранённые области каждой товарной строки и НДС; совпадение = однозначное сопоставление при IoU ≥ 0,5. Строка полная, если совпали все четыре поля. Лишние кандидаты подсчитаны только внутри прямоугольной области сохранённых полей. Шапка и общий итог в численные метрики не входят. Результат успешного распознавания не гарантирует точные печатные границы, а OCR-области могут иметь отступы: это сравнение с доступным результатом, не независимая разметка всех линий и ячеек. Сравнивается геометрия полей, а не правильность их логического порядка; на повёрнутом №23 она может совпасть при перепутанных строках и столбцах. Отдельно нужно проверить лишние столбцы и таблицу целиком, включая шапку и итог.</p><table><tr><th>Модель</th><th>Поля совпали с сохранёнными</th><th>Строки: все поля</th><th>Чеки: все поля</th><th>Не сопоставлено прогнозов внутри области</th><th>Медиана / P90 / максимум, мс; превышений 300 мс</th></tr>{rows}</table><p>Время — сохранённый замер PicoDet + модели на ROI, CPU; чтение файла, загрузка, выпрямление, проверка и вывод исключены. Четыре ранее обработанных фото и 19 новых измерены в разные запуски; это не доказательство общего лимита 300 мс. Метрики включают отсутствующий ROI как пропуск. Оценки качества получены без нового OCR-прохода.</p></section><section><h2>Как сопоставлены данные</h2><p>Координаты сохранённых полей уже хранятся в исходной системе или восстанавливаются по сохранённой карте rectification_map.npz. По совпадению изображений определяется поворот 0°, 90° или 180° и координаты возвращаются к исходному фото. Предсказания Table Transformer построены пересечением обнаруженных строк и столбцов; остальные модели возвращают прямоугольники ячеек. Алгоритм сопоставления сначала выбирает максимальное число однозначных пар с IoU ≥ 0,5, затем — максимальную сумму IoU этих пар. Если модель не нашла таблицу или не вернула ячейки, поля считаются пропущенными.</p></section>{''.join(cards)}</main></body></html>'''
 REPORT.write_text(doc,encoding='utf8')
 print('summary',json.dumps(agg,ensure_ascii=False));print('report',REPORT,REPORT.stat().st_size)
if __name__=='__main__':main()
