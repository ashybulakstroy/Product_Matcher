"""CPU experiments with author-published DocLayNet YOLO11 n/s/m weights."""
import hashlib
import json
import os
import time
import traceback
from pathlib import Path
os.environ['CUDA_VISIBLE_DEVICES']=''
os.environ['YOLO_CONFIG_DIR']=str(Path(os.environ['TEMP'])/'grid_maker_ultralytics')
os.environ['MPLCONFIGDIR']=str(Path(os.environ['TEMP'])/'grid_maker_matplotlib')
import cv2
import numpy as np
import torch
from ultralytics import YOLO

ROOT=Path(__file__).resolve().parent.parent
samples=json.loads((ROOT/'reports/layout_benchmark_results.json').read_text(encoding='utf8'))['samples']
out=Path(os.environ['TEMP'])/'grid_maker_layout_compare';out.mkdir(exist_ok=True)
dest=ROOT/'reports/yolo11_benchmark_results.json'
torch.set_num_threads(4)
data={'mode':'PyTorch CPU, 4 threads, conf 0.5, imgsz 1280, model default rect, no OCR',
      'note':'First predict includes Ultralytics internal predictor setup/warmup; not comparable to ONNX inference only.',
      'models':{}}
for variant in ('n','s','m'):
    name='yolo11'+variant+'_doc_layout';path=ROOT/'models/yolo11_doclayout'/f'{name}.pt'
    modelinfo={'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'results':[]}
    data['models'][name]=modelinfo
    try:
        t=time.perf_counter();model=YOLO(str(path));modelinfo['load_ms']=(time.perf_counter()-t)*1000
        modelinfo['classes']={str(k):v for k,v in model.names.items()}
        table_ids=[k for k,v in model.names.items() if v.lower()=='table']
        if len(table_ids)!=1:raise ValueError('Table class not found')
    except Exception:
        modelinfo['load_error']=traceback.format_exc();dest.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8');continue
    for x in samples:
        img=cv2.imdecode(np.fromfile(x['path'],np.uint8),1)
        record={'sha256':x['sha256']}
        start=time.perf_counter()
        try:
            prediction=model.predict(img,device='cpu',imgsz=1280,conf=.5,verbose=False,save=False)[0]
            record['wall_ms']=(time.perf_counter()-start)*1000
            b=prediction.boxes
            raw=[{'class_id':int(c),'score':float(s),'xyxy':[float(v) for v in xy]} for xy,s,c in zip(b.xyxy.cpu().numpy(),b.conf.cpu().numpy(),b.cls.cpu().numpy())]
            boxes=[r for r in raw if r['class_id']==table_ids[0]]
            record.update(status='detected' if boxes else 'no_detection',boxes=boxes,all_detections=raw,stages_ms=prediction.speed)
            vis=img.copy()
            for box in boxes:
                a=np.rint(box['xyxy']).astype(int);cv2.rectangle(vis,tuple(a[:2]),tuple(a[2:]),(0,165,255),3)
            file=out/(name+'_'+x['sha256'][:16]+'.jpg')
            cv2.imencode('.jpg',vis,[cv2.IMWRITE_JPEG_QUALITY,88])[1].tofile(str(file));record['overlay']=str(file)
        except Exception:
            record.update(status='error',wall_ms=(time.perf_counter()-start)*1000,error=traceback.format_exc())
        modelinfo['results'].append(record)
        dest.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
        print(name,x['sha256'][:12],record['status'],len(record.get('boxes',[])),round(record['wall_ms']),flush=True)
