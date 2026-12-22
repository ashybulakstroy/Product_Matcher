import os,json,statistics,time
from pathlib import Path
import cv2,numpy as np
from receipt_cascade_experiment import Cascade
R=Path(__file__).resolve().parent.parent;T=Path(os.environ['TEMP'])/'receipt_cascade_allow_paper_edge';T.mkdir(exist_ok=True)
inv=json.loads((R/'data/dataset_inventory.json').read_text(encoding='utf8'))['images'];engine=Cascade()
indices=[0,1,2,3,4,5,6,8,10,12,13,15,16,18,21,39,28,31,32,38,43,45,37]+[i for i in range(54) if i not in {0,1,2,3,4,5,6,8,10,12,13,15,16,18,21,39,28,31,32,38,43,45,37}]
data={'model_load_ms':{'fairscan':engine.load_fair_ms,'flattener':engine.load_gate_ms,'picodet':engine.load_pico_ms},'results':[],'description':'three warm calls, representative median-total call; CPU 4 threads'}
for idx in indices:
 x=inv[idx];t=time.perf_counter();im=cv2.imdecode(np.fromfile(str(R/x['path']),np.uint8),1);read_ms=(time.perf_counter()-t)*1000
 engine.process(im);runs=[engine.process(im) for _ in range(3)];runs.sort(key=lambda x:x['timings_ms']['total_ms']);out=runs[1];out['total_repeats_ms']=[r['timings_ms']['total_ms'] for r in runs];out.update(index=idx,sha256=x['sha256'],path=x['path'],read_ms=read_ms)
 vis=im.copy()
 for box,color in [(out['fair_paper_roi'],(0,160,255)),(out['paper_roi'],(0,190,0)),(out['table_roi'],(0,0,255))]:
  if box:cv2.rectangle(vis,tuple(box[:2]),tuple(box[2:]),color,max(3,im.shape[1]//300))
 cv2.imencode('.jpg',vis,[cv2.IMWRITE_JPEG_QUALITY,84])[1].tofile(str(T/f'{idx}.jpg'));data['results'].append(out)
 (R/'reports/каскад_край_бумаги_данные.json').write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
 print(idx,out['status'],out['route'],'long',out['long_triggered'],round(out['timings_ms']['total_ms']),','.join(out['reasons']),flush=True)
