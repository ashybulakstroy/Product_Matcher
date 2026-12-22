"""Run RapidAI YOLO once on distinct failed project-18 inputs, produce review data."""
import hashlib
import json
import os
import time
import traceback
from pathlib import Path
import cv2
import numpy as np
from rapid_table_det.predictor import YoloDet

ROOT=Path(__file__).resolve().parent.parent
SOURCE=Path(r'C:\Work\Projects\Prj_18_OCR_2\data\output')
out=Path(os.environ['TEMP'])/'grid_maker_failed18'
out.mkdir(exist_ok=True)
model_path=ROOT/'models/rapid_table_det/yolo_obj_det.onnx'
expected='4f50f50658df28e7d1ff5d6b57de137ee95d46845e6f0775ba8c9d0a15650acd'
if hashlib.sha256(model_path.read_bytes()).hexdigest()!=expected:
    raise ValueError('Unexpected YOLO weights')
groups={}
def add_image(data, source, evidence):
    image=cv2.imdecode(np.frombuffer(data,dtype=np.uint8),cv2.IMREAD_COLOR)
    if image is None:
        key='bytes:'+hashlib.sha256(data).hexdigest()
    else:
        key='pixels:'+hashlib.sha256(str(image.shape).encode()+image.tobytes()).hexdigest()
    sha=hashlib.sha256(data).hexdigest()
    groups.setdefault(key,{'sha256':sha,'path':str(source),'jobs':[]})['jobs'].append(evidence)
for path in sorted(SOURCE.glob('*/error.json')):
    job=path.parent
    err=json.loads(path.read_text(encoding='utf8')).get('error','')
    if not any(t in err.lower() for t in ('сетка','сетки','сетку','столбц')):
        continue
    original=job/'input.bin'
    if not original.exists():
        continue
    add_image(original.read_bytes(),original,{'id':job.name,'error':err,'type':'job_error'})
exp=SOURCE.parent/'experiment_reports/grid_speed_v3/results.json'
if exp.exists():
    rows=json.loads(exp.read_text(encoding='utf8')).get('results',[])
    seen=set()
    for row in rows:
        if row.get('status')!='error' or row.get('orientation')!='original': continue
        image_path=Path(row.get('photo_path',''))
        if not image_path.is_file(): continue
        key=(str(image_path),row.get('mode'))
        if key in seen: continue
        seen.add(key)
        add_image(image_path.read_bytes(),image_path,{'id':'grid_speed_v3','type':'experimental_variant',
                  'mode':row.get('mode'),'error':row.get('error','')})
start=time.perf_counter()
model=YoloDet({'model_path':str(model_path),'use_cuda':False,'use_dml':False})
report={'scope':'output job error.json with grid/column failures plus grid_speed_v3 experimental errors; decoded-pixel dedup; not full historical dataset',
        'model':'RapidAI YOLO object-only', 'model_sha256':expected,'threshold':0.7,'warmup':False,
        'load_ms':(time.perf_counter()-start)*1000,'results':[]}
for item in groups.values():
    im=cv2.imdecode(np.fromfile(item['path'],np.uint8),cv2.IMREAD_COLOR)
    item['image_size']=None if im is None else [im.shape[1],im.shape[0]]
    t=time.perf_counter()
    try:
        if im is None: raise ValueError('image could not be decoded')
        pred,_=model(cv2.cvtColor(im,cv2.COLOR_BGR2RGB),score=0.7)
        item['wall_ms']=(time.perf_counter()-t)*1000
        item['status']='detected' if pred else 'no_detection'
        item['boxes']=[{'score':float(s),'xyxy':b.tolist()} for s,b in pred]
        overlay=im.copy()
        for _,b in pred: cv2.rectangle(overlay,tuple(b[:2]),tuple(b[2:]),(0,165,255),3)
        path=out/(item['sha256'][:16]+'.jpg')
        cv2.imencode('.jpg',overlay,[cv2.IMWRITE_JPEG_QUALITY,90])[1].tofile(str(path))
        item['overlay']=str(path)
    except Exception:
        item.update(status='error',wall_ms=(time.perf_counter()-t)*1000,error=traceback.format_exc())
    report['results'].append(item)
    (out/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf8')
    print(item['sha256'][:12],len(item['jobs']),item['status'],round(item['wall_ms']),len(item.get('boxes',[])),flush=True)
