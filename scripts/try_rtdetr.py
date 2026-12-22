"""Official Paddle ONNX cell detector; CPU, no OCR, exploratory evaluation."""
import hashlib
import html
import json
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parent.parent
NAMES = ['receipt_short_51040.jpg', 'receipt_fold_36981.jpg', 'receipt_long_grid.png',
         'receipt_29464.jpg', 'receipt_32596.jpg', 'receipt_six_columns.jpg',
         'receipt_2142830460.jpg', 'receipt_2142830502.jpg']
MODEL = ROOT / 'models' / 'rtdetr_wired.onnx'
SHA = 'bf5490020512a31f43813d90feadae9526a2c3474ffe807571f2c23594f5958f'
if hashlib.sha256(MODEL.read_bytes()).hexdigest() != SHA:
    raise RuntimeError('unexpected model hash')
out = ROOT / 'reports' / 'rtdetr'
out.mkdir(parents=True, exist_ok=True)
opts = ort.SessionOptions()
opts.intra_op_num_threads = 4
start=time.perf_counter()
session=ort.InferenceSession(str(MODEL), sess_options=opts, providers=['CPUExecutionProvider'])
report={'model':'PaddlePaddle RT-DETR-L_wired_table_cell_det ONNX', 'sha256':SHA,
        'source':'https://huggingface.co/PaddlePaddle/RT-DETR-L_wired_table_cell_det_onnx',
        'providers':session.get_providers(), 'threads':4, 'load_ms':1000*(time.perf_counter()-start),
        'preprocessing':'Paddle inference.yml: RGB, resize 640x640 cubic, float /255, CHW',
        'threshold':0.5,'ocr':False,'results':[]}
inventory=json.loads((ROOT/'data/dataset_inventory.json').read_text(encoding='utf-8'))

def run_case(name,item,roi=None):
    image=cv2.imdecode(np.fromfile(str(ROOT/item['path']),dtype=np.uint8),1)
    region=image if roi is None else image[roi[1]:roi[3],roi[0]:roi[2]]
    start=time.perf_counter()
    h,w=region.shape[:2]
    rgb=cv2.cvtColor(region,cv2.COLOR_BGR2RGB)
    inp=cv2.resize(rgb,(640,640),interpolation=cv2.INTER_CUBIC).astype(np.float32)/255.0
    inp=np.ascontiguousarray(inp.transpose(2,0,1)[None])
    feed={'image':inp,'im_shape':np.array([[640,640]],dtype=np.float32),
          'scale_factor':np.array([[640/h,640/w]],dtype=np.float32)}
    prep_ms=(time.perf_counter()-start)*1000
    t=time.perf_counter()
    raw,counts=session.run(None,feed)
    inference_ms=(time.perf_counter()-t)*1000
    # Match publisher's DetPostProcess default score > 0.5 and class >= 0.
    raw=np.asarray(raw)[:int(counts[0])]
    boxes=raw[(raw[:,1]>0.5)&(raw[:,0]>=0)]
    total_ms=(time.perf_counter()-start)*1000
    offset=np.array([roi[0],roi[1],roi[0],roi[1]]) if roi else np.zeros(4)
    vis=image.copy()
    if roi:
        cv2.rectangle(vis,(roi[0],roi[1]),(roi[2],roi[3]),(0,165,255),2)
    for box in boxes:
        xy=np.round(box[2:6]+offset).astype(int)
        xy[[0,2]]=np.clip(xy[[0,2]],0,image.shape[1]-1)
        xy[[1,3]]=np.clip(xy[[1,3]],0,image.shape[0]-1)
        cv2.rectangle(vis,tuple(xy[:2]),tuple(xy[2:]),(255,0,255),1)
    suffix='manual_roi' if roi else 'original'
    fname=item['sha256'][:12]+'_'+suffix+'.jpg'
    cv2.imencode('.jpg',vis,[cv2.IMWRITE_JPEG_QUALITY,88])[1].tofile(str(out/fname))
    return {'case':name,'sha256':item['sha256'],'mode':suffix,'roi_xyxy':roi,
            'status':'returned_cells' if len(boxes) else 'no_cells','cell_count':len(boxes),
            'preprocessing_ms':prep_ms,'inference_ms':inference_ms,'total_ms':total_ms,
            'all_native_predictions':raw.tolist(),'overlay':fname}

for name in NAMES:
    item=next(x for x in inventory['images'] if any(s.replace('\\','/').endswith('/'+name) for s in x['sources']))
    modes=[None] if name != 'receipt_29464.jpg' else [None,[175,505,690,1410]]
    for roi in modes:
        try:
            result=run_case(name,item,roi)
        except Exception:
            result={'case':name,'mode':'manual_roi' if roi else 'original','status':'error','error':traceback.format_exc()}
        report['results'].append(result)
        (out/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
        print(name,result['mode'],result['status'],result.get('cell_count'),round(result.get('inference_ms',0)),flush=True)
rows=[]
for r in report['results']:
    img=f'<a href="{r["overlay"]}">изображение</a>' if r.get('overlay') else '—'
    rows.append(f'<tr><td>{html.escape(r["case"])}</td><td>{r["mode"]}</td><td>{r["status"]}</td><td>{r.get("cell_count","—")}</td><td>{r.get("inference_ms",0):.0f}</td><td>{img}</td></tr>')
(out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>RT-DETR</title><h1>Пробные запуски RT-DETR Wired</h1><p>CPU, без OCR, порог модели 0,5; фиолетовые прямоугольники — прогноз ячеек. Точность не подтверждена. Режим manual_roi использует вручную заданную область.</p><table border="1" cellpadding="5"><tr><th>Изображение</th><th>Вход</th><th>Статус</th><th>Ячейки</th><th>Inference мс</th><th>Наложение</th></tr>'+''.join(rows)+'</table>',encoding='utf-8')
