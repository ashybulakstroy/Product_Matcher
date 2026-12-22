"""Evaluate official UVDoc on actual receipt photos, write temporary renderings."""
import hashlib
import json
import os
import time
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

ROOT=Path(__file__).resolve().parent.parent
out=Path(os.environ['TEMP'])/'grid_maker_uvdoc'
out.mkdir(exist_ok=True)
model=ROOT/'models/uvdoc_paddle.onnx'
expected='54cab30dc2cf347b4f3d6971c833b1c3d84f5ef17280f1f6d15796bff20e63d6'
assert hashlib.sha256(model.read_bytes()).hexdigest()==expected
opts=ort.SessionOptions(); opts.intra_op_num_threads=4
start=time.perf_counter()
session=ort.InferenceSession(str(model),sess_options=opts,providers=['CPUExecutionProvider'])
results={'load_ms':(time.perf_counter()-start)*1000,'sha256':expected,'threads':4,
         'provider':session.get_providers(),'images':[]}
inventory=json.loads((ROOT/'data/dataset_inventory.json').read_text(encoding='utf8'))
for name in ['receipt_short_51040.jpg','receipt_fold_36981.jpg','receipt_long_grid.png','receipt_29464.jpg','receipt_32596.jpg','receipt_2142830502.jpg']:
    item=next(x for x in inventory['images'] if any(s.replace('\\','/').endswith('/'+name) for s in x['sources']))
    image=cv2.imdecode(np.fromfile(str(ROOT/item['path']),np.uint8),1)
    t=time.perf_counter()
    x=np.ascontiguousarray(image.astype(np.float32).transpose(2,0,1)[None]/255)
    prep=(time.perf_counter()-t)*1000
    start=time.perf_counter()
    y=session.run(None,{'image':x})[0]
    elapsed=(time.perf_counter()-start)*1000
    result=np.clip(y[0].transpose(1,2,0)*255,0,255).astype(np.uint8)
    # Paddle's postprocess reverses to RGB for PIL; cv2 encoding expects BGR.
    dest=out/(item['sha256'][:12]+'.jpg')
    cv2.imencode('.jpg',result,[cv2.IMWRITE_JPEG_QUALITY,90])[1].tofile(str(dest))
    results['images'].append({'case':name,'sha256':item['sha256'],'input_shape':list(image.shape),
                             'output_shape':list(result.shape),'preprocessing_ms':prep,'inference_ms':elapsed,
                             'output':str(dest)})
    (out/'results.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
    print(name,round(elapsed),result.shape,flush=True)
