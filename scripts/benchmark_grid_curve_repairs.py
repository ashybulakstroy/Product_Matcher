"""Compare grid fitting options on difficult examples; no production mutation."""
import json,math,os,sys,time
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'App'/'grid')]
from receipt_roi_validator import ReceiptValidator
from App.geometry.autogrid_gridrefine_v3.fitter import fit_grid
TEMP=Path(os.environ['TEMP'])/'grid_curve_repairs';OUT=ROOT/'reports/проверка_качества_кривых_данные.json'
def elapsed(t):return (time.perf_counter()-t)*1000
def main():
 TEMP.mkdir(exist_ok=True);cv2.setNumThreads(4)
 inv=json.loads((ROOT/'data/dataset_inventory.json').read_text(encoding='utf8'))['images'];det=ReceiptValidator(threads=4)
 blank=np.full((240,180,3),255,np.uint8);det.table(blank)
 try:fit_grid(blank,[0,0,180,240])
 except Exception:pass
 data={'setup':{'cases':[2,10,17,23,32,43,45],'warmup':'synthetic only','run_per_variant':1,'note':'single cached detected box within image; timings not end-to-end'},'images':[]}
 for i in data['setup']['cases']:
  im=cv2.imdecode(np.fromfile(str(ROOT/inv[i]['path']),np.uint8),1);h,w=im.shape[:2];t=time.perf_counter();boxes=det.table(im);detect=elapsed(t)
  case={'index':i,'pico_ms':detect,'boxes':boxes,'variants':{}}
  if len(boxes)==1:
   b=boxes[0]['xyxy'];pad=max(26,round(.04*(b[2]-b[0])));roi=[max(0,math.floor(b[0]-pad)),max(0,math.floor(b[1]-pad)),min(w,math.ceil(b[2]+pad)),min(h,math.ceil(b[3]+pad))];case['roi']=roi
   for name,relaxed,anchor in [('standard',False,False),('anchor',False,True),('relaxed_anchor',True,True)]:
    t=time.perf_counter()
    try:
     f=fit_grid(im,roi,relaxed_horizontal_support=relaxed,anchor_right=anchor);dt=elapsed(t);vis=f.pop('overlay');cv2.rectangle(vis,roi[:2],roi[2:],(0,165,255),max(2,w//400));cv2.imencode('.jpg',vis,[cv2.IMWRITE_JPEG_QUALITY,85])[1].tofile(str(TEMP/f'{i}_{name}.jpg'));case['variants'][name]={'ms':dt,**f}
    except Exception as e:case['variants'][name]={'ms':elapsed(t),'error':str(e)}
  data['images'].append(case);OUT.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8');print(i,[(k,round(v['ms'])) for k,v in case['variants'].items()],flush=True)
if __name__=='__main__':main()
