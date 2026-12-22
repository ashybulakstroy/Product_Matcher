"""A/B experiment: full cascade with smaller margins vs original-source cropping."""
import json,os,time,statistics
from pathlib import Path
import cv2,numpy as np
from receipt_cascade_experiment import Cascade
R=Path(__file__).resolve().parent.parent;T=Path(os.environ['TEMP'])/'roi_padding_ab';T.mkdir(exist_ok=True)
inv=json.loads((R/'data/dataset_inventory.json').read_text(encoding='utf8'))['images'];engine=Cascade();policies=['small_padding','original_full_padding'];output={'policies':policies,'model_load_ms':{'fairscan':engine.load_fair_ms,'flattener':engine.load_gate_ms,'picodet':engine.load_pico_ms},'results':[]}
for idx in range(54):
 item=inv[idx];t=time.perf_counter();im=cv2.imdecode(np.fromfile(str(R/item['path']),np.uint8),1);read_ms=(time.perf_counter()-t)*1000; row={'index':idx,'sha256':item['sha256'],'path':item['path'],'size':[im.shape[1],im.shape[0]],'read_ms':read_ms,'policies':{}}
 for policy in policies:
  engine.policy=policy;engine.process(im);runs=[engine.process(im) for _ in range(3)];runs.sort(key=lambda x:x['timings_ms']['total_ms']);out=runs[1];out['total_repeats_ms']=[r['timings_ms']['total_ms'] for r in runs];row['policies'][policy]=out
 vis=im.copy()
 for policy,color in [('small_padding',(255,140,0)),('original_full_padding',(0,140,255))]:
  b=row['policies'][policy]['table_roi']
  if b:cv2.rectangle(vis,tuple(b[:2]),tuple(b[2:]),color,max(3,im.shape[1]//300))
 cv2.imencode('.jpg',vis,[cv2.IMWRITE_JPEG_QUALITY,84])[1].tofile(str(T/f'{idx}.jpg'));output['results'].append(row)
 (R/'reports/сравнение_запаса_двух_режимов_данные.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf8')
 print(idx,*[f"{policy}:{row['policies'][policy]['status']}/{row['policies'][policy]['route']}/{row['policies'][policy]['timings_ms']['total_ms']:.0f}ms/{','.join(row['policies'][policy]['reasons'])}" for policy in policies],flush=True)
