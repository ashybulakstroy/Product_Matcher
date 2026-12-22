"""Measure RapidAI object detector alone, no document edge/orientation models."""
import json
import os
import time
import traceback
from pathlib import Path
import cv2
import numpy as np
from rapid_table_det.predictor import YoloDet

ROOT=Path(__file__).resolve().parent.parent
out=Path(os.environ['TEMP'])/'grid_maker_table_yolo'
out.mkdir(exist_ok=True)
inventory=json.loads((ROOT/'data/dataset_inventory.json').read_text(encoding='utf8'))
t=time.perf_counter()
model=YoloDet({'model_path':str(ROOT/'models/rapid_table_det/yolo_obj_det.onnx'),'use_cuda':False,'use_dml':False})
result={'load_ms':(time.perf_counter()-t)*1000,'threshold':0.7,'model':'RapidAI YOLO object-only','images':[]}
for name in ['receipt_short_51040.jpg','receipt_fold_36981.jpg','receipt_long_grid.png','receipt_29464.jpg','receipt_32596.jpg','receipt_six_columns.jpg','receipt_2142830460.jpg','receipt_2142830502.jpg']:
    item=next(x for x in inventory['images'] if any(s.replace('\\','/').endswith('/'+name) for s in x['sources']))
    image=cv2.imdecode(np.fromfile(str(ROOT/item['path']),np.uint8),1)
    entry={'case':name,'sha256':item['sha256']}
    t=time.perf_counter()
    try:
        pred,_=model(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),score=0.7)
        entry['wall_ms']=(time.perf_counter()-t)*1000
        entry['boxes']=[{'score':float(score),'xyxy':box.tolist()} for score,box in pred]
        entry['status']='detected' if pred else 'no_detection'
        for score,box in pred:
            cv2.rectangle(image,tuple(box[:2]),tuple(box[2:]),(0,165,255),3)
        path=out/(item['sha256'][:12]+'.jpg')
        cv2.imencode('.jpg',image,[cv2.IMWRITE_JPEG_QUALITY,88])[1].tofile(str(path))
        entry['output']=str(path)
    except Exception:
        entry.update(status='error',error=traceback.format_exc(),wall_ms=(time.perf_counter()-t)*1000)
    result['images'].append(entry)
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(name,entry['status'],round(entry['wall_ms']),flush=True)
