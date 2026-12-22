"""CPU-only comparison of available table-region models on frozen failure cases."""
import hashlib
import json
import os
import time
import traceback
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image
from rapid_table_det.predictor import YoloDet

ROOT=Path(__file__).resolve().parent.parent
TEMP=Path(os.environ['TEMP'])/'grid_maker_failed18'
samples=json.loads((TEMP/'results.json').read_text(encoding='utf8'))['results']
out=Path(os.environ['TEMP'])/'grid_maker_layout_compare';out.mkdir(exist_ok=True)
output=ROOT/'reports/layout_benchmark_results.json'
mean=np.array([.485,.456,.406],np.float32);std=np.array([.229,.224,.225],np.float32)
opts=ort.SessionOptions();opts.intra_op_num_threads=4;opts.log_severity_level=3
start=time.perf_counter()
pp=ort.InferenceSession(str(ROOT/'models/pp_doclayout_s_stefanj0.onnx'),opts,providers=['CPUExecutionProvider'])
pp_load=(time.perf_counter()-start)*1000
others={}
other_load={}
for name,filename in [('picodet_table','picodet_layout_1x_table.onnx'),('picodet_3cls','picodet-s_layout_3cls.onnx')]:
    start=time.perf_counter()
    others[name]=ort.InferenceSession(str(ROOT/'models'/filename),opts,providers=['CPUExecutionProvider'])
    other_load[name]=(time.perf_counter()-start)*1000
start=time.perf_counter()
yolo=YoloDet({'model_path':str(ROOT/'models/rapid_table_det/yolo_obj_det.onnx'),'use_cuda':False,'use_dml':False,'intra_op_num_threads':4})
yolo_load=(time.perf_counter()-start)*1000
data={'model_hashes':{'pp_doclayout_s':hashlib.sha256((ROOT/'models/pp_doclayout_s_stefanj0.onnx').read_bytes()).hexdigest(),
 'rapid_yolo':hashlib.sha256((ROOT/'models/rapid_table_det/yolo_obj_det.onnx').read_bytes()).hexdigest(),
 'picodet_table':hashlib.sha256((ROOT/'models/picodet_layout_1x_table.onnx').read_bytes()).hexdigest(),
 'picodet_3cls':hashlib.sha256((ROOT/'models/picodet-s_layout_3cls.onnx').read_bytes()).hexdigest()},
 'threshold':0.5,'onnx_threads':4,'warmup':False,'provider':'CPUExecutionProvider',
 'load_ms':{'pp_doclayout_s':pp_load,'rapid_yolo':yolo_load,**other_load},'samples':[]}
for x in samples:
    sample={'sha256':x['sha256'],'path':x['path'],'jobs':x['jobs'],'models':{}}
    image=cv2.imdecode(np.fromfile(x['path'],np.uint8),1); h,w=image.shape[:2]
    for model in ['pp_doclayout_s','pp_doclayout_cubic','picodet_table','picodet_3cls','rapid_yolo']:
        t=time.perf_counter()
        try:
            if model!='rapid_yolo':
                rgb=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
                ih,iw=(800,608) if model=='picodet_table' else (480,480)
                pic=(cv2.resize(rgb,(iw,ih),interpolation=cv2.INTER_CUBIC) if model!='pp_doclayout_s'
                     else Image.fromarray(rgb).resize((480,480),Image.Resampling.BILINEAR))
                a=(np.asarray(pic,dtype=np.float32)/255-mean)/std
                chw=np.ascontiguousarray(a.transpose(2,0,1)[None])
                sf=np.array([[ih/h,iw/w]],np.float32)
                prep_ms=(time.perf_counter()-t)*1000
                sess=pp if model.startswith('pp_doclayout') else others[model]
                ti=time.perf_counter();pred,count=sess.run(None,{'image':chw,'scale_factor':sf});infer_ms=(time.perf_counter()-ti)*1000
                raw=np.asarray(pred)[:int(count[0])]
                class_id={'pp_doclayout_s':8,'pp_doclayout_cubic':8,'picodet_table':0,'picodet_3cls':1}[model]
                boxes=[{'class_id':int(row[0]),'score':float(row[1]),'xyxy':[float(v) for v in row[2:6]]} for row in raw if int(row[0])==class_id and row[1]>=.5]
                native=raw.tolist()
            else:
                pred,_=yolo(cv2.cvtColor(image,cv2.COLOR_BGR2RGB),score=.5)
                boxes=[{'class_id':0,'score':float(score),'xyxy':[float(v) for v in b]} for score,b in pred]
                prep_ms=None;infer_ms=None;native=None
            wall_ms=(time.perf_counter()-t)*1000
            vis=image.copy()
            for box in boxes:
                a=np.rint(box['xyxy']).astype(int);cv2.rectangle(vis,tuple(a[:2]),tuple(a[2:]),(0,165,255),3)
            path=out/(model+'_'+x['sha256'][:16]+'.jpg')
            cv2.imencode('.jpg',vis,[cv2.IMWRITE_JPEG_QUALITY,88])[1].tofile(str(path))
            res={'status':'detected' if boxes else 'no_detection','boxes':boxes,'raw_predictions':native,
                 'wall_ms':wall_ms,'preprocessing_ms':prep_ms,'inference_ms':infer_ms,'overlay':str(path)}
        except Exception:
            res={'status':'error','error':traceback.format_exc(),'wall_ms':(time.perf_counter()-t)*1000}
        sample['models'][model]=res
        print(x['sha256'][:12],model,res['status'],len(res.get('boxes',[])),round(res['wall_ms']),flush=True)
    data['samples'].append(sample)
    output.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
