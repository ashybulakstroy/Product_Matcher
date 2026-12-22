import os,json,time,statistics,base64,collections,html
from pathlib import Path
import cv2,numpy as np
import sys as _sys
_sys.path[:0]=[str(Path(__file__).resolve().parent.parent/'App'/'grid')]
from receipt_roi_validator import ReceiptValidator
R=Path(__file__).resolve().parent.parent;T=Path(os.environ['TEMP'])/'receipt_validation_v1';T.mkdir(exist_ok=True)
inv=json.loads((R/'data/dataset_inventory.json').read_text(encoding='utf8'))['images'];t=time.perf_counter();validator=ReceiptValidator();load_ms=(time.perf_counter()-t)*1000
rows=[]
for i in range(54):
 p=R/inv[i]['path'];t=time.perf_counter();im=cv2.imdecode(np.fromfile(str(p),np.uint8),1);read_ms=(time.perf_counter()-t)*1000
 validator.run(im);runs=[validator.run(im) for _ in range(3)];run=sorted(runs,key=lambda x:x['timings_ms']['total_ms'])[1];run['all_total_ms']=[x['timings_ms']['total_ms'] for x in runs];run.update(index=i,sha256=inv[i]['sha256'],read_ms=read_ms)
 vis=im.copy(); candidate=run['candidate']
 if candidate:cv2.polylines(vis,[np.rint(candidate['polygon']).astype(np.int32)],True,(0,190,0) if run['status']=='candidate_passed_checks' else (0,150,255),max(3,im.shape[1]//300))
 for b in run['table_boxes']:
  q=np.rint(b['xyxy']).astype(int);cv2.rectangle(vis,tuple(q[:2]),tuple(q[2:]),(0,0,255),max(2,im.shape[1]//350))
 cv2.imencode('.jpg',vis,[cv2.IMWRITE_JPEG_QUALITY,83])[1].tofile(str(T/f'{i}.jpg'));rows.append(run);print(i,run['status'],','.join(run['reasons']),round(run['timings_ms']['total_ms'],1),flush=True)
result={'model_load_ms':load_ms,'rows':rows};(R/'reports/проверка_roi_чека_тайминги.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
