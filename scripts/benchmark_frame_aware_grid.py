"""One-pass experiment: larger initial ROI and frame-aware grid-edge check.

This script benchmarks a candidate, not a validated production detector.
"""
import json
import math
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT/'scripts'), str(ROOT/'App'/'grid')]
from receipt_roi_validator import ReceiptValidator
from benchmark_fast_router import nodes_from_fit
from App.geometry.autogrid_gridrefine_v3.fitter import fit_grid
from App.geometry.grid_completeness import audit_printed_rows

TEMP = Path(os.environ['TEMP'])/'grid_frame_aware_once'
OUT = ROOT/'reports/учет_края_кадра_данные.json'
def elapsed(t): return (time.perf_counter()-t)*1000

def check(im, roi, fit):
    if fit.get('status') != 'CURVES_FITTED': return False, 'fit_'+str(fit.get('status')), None
    hp,vp=fit.get('h_positions',[]),fit.get('v_positions',[])
    x0,y0,x1,y1=roi; h,w=im.shape[:2]
    if len(hp)<3 or len(vp)!=5:return False,'boundary_count',None
    if min(np.diff(hp))<8 or max(np.diff(hp))>.5*(y1-y0):return False,'horizontal_spacing',None
    if min(np.diff(vp))<=4:return False,'vertical_spacing',None
    try:
        n=nodes_from_fit(fit,roi)
        if not np.isfinite(n).all(): return False,'invalid_intersections',None
        if (np.diff(n[:,:,0],axis=1)<=4).any() or (np.diff(n[:,:,1],axis=0)<=4).any():return False,'crossing_lines',None
        # A search ROI edge is suspicious only when there are still pixels beyond it.
        # A frame edge is not a rejection; partial visibility remains explicitly unknown.
        if ((x0>0 and n[:,:,0].min()<x0+4) or (x1<w and n[:,:,0].max()>x1-4)
            or (y0>0 and n[:,:,1].min()<y0+4) or (y1<h and n[:,:,1].max()>y1-4)):
            return False,'grid_hits_internal_roi_edge',None
        ok,info=audit_printed_rows(im[y0:y1,x0:x1],n-np.array([x0,y0]),paper_bbox=None)
        return bool(ok),'audit_pass' if ok else 'audit_'+str(info.get('reason')),info
    except Exception as e:return False,'gate_exception_'+type(e).__name__,None

def run(det,im):
    start=time.perf_counter();t=time.perf_counter(); boxes=det.table(im); timings={'picodet':elapsed(t)}
    out={'boxes':boxes,'decision':'not_confident','timings_ms':timings,'fit':None,'audit':None}
    overlay=im.copy(); h,w=im.shape[:2]
    if len(boxes)!=1:
        out['reason']='table_not_found' if not boxes else 'multiple_tables'
    else:
        b=boxes[0]['xyxy']; pad=max(26,round(.04*(b[2]-b[0])))
        roi=[max(0,math.floor(b[0]-pad)),max(0,math.floor(b[1]-pad)),min(w,math.ceil(b[2]+pad)),min(h,math.ceil(b[3]+pad))]
        out.update(roi=roi,pad_px=pad,roi_touches_frame={'left':roi[0]==0,'top':roi[1]==0,'right':roi[2]==w,'bottom':roi[3]==h})
        t=time.perf_counter()
        try:
            fit=fit_grid(im,roi,relaxed_horizontal_support=False,anchor_right=False); timings['fit']=elapsed(t);overlay=fit.get('overlay',overlay)
            out['fit']={k:fit.get(k) for k in ('status','horizontal_boundaries','vertical_boundaries','h_positions','v_positions')}
            t=time.perf_counter(); ok,why,audit=check(im,roi,fit);timings['gate']=elapsed(t);out.update(reason=why,audit=audit)
            if ok:out['decision']='candidate_passed_checks'
        except Exception as exc:timings['fit_or_error']=elapsed(t);out['reason']='exception_'+type(exc).__name__
        cv2.rectangle(overlay,(roi[0],roi[1]),(roi[2],roi[3]),(0,165,255),max(2,w//400))
    timings['total']=elapsed(start)
    return out,overlay

def main():
    TEMP.mkdir(exist_ok=True);cv2.setNumThreads(4)
    inventory=json.loads((ROOT/'data/dataset_inventory.json').read_text(encoding='utf8'))['images']
    before=json.loads((ROOT/'reports/быстрый_роутер_данные.json').read_text(encoding='utf8'))['images']
    t=time.perf_counter();det=ReceiptValidator(threads=4);load=elapsed(t)
    blank=np.full((240,180,3),255,np.uint8);det.table(blank)
    try:fit_grid(blank,[0,0,180,240],relaxed_horizontal_support=False,anchor_right=False)
    except Exception:pass
    result={'setup':{'runs_per_photo':1,'warmup':'synthetic blank only','threads':4,'model_load_ms':load,
                     'strategy':'single PicoDet; one fit using 4% pad >=26px; frame-aware ROI-edge gate; no tiles or fallback',
                     'caveat':'frame contact allowed but visible completeness and orientation not proven; no hard timeout'},'images':[]}
    for i in range(54):
        x=inventory[i]; t=time.perf_counter();im=cv2.imdecode(np.fromfile(str(ROOT/x['path']),np.uint8),1);read=elapsed(t)
        record,overlay=run(det,im);cv2.imencode('.jpg',overlay,[cv2.IMWRITE_JPEG_QUALITY,84])[1].tofile(str(TEMP/f'{i}.jpg'))
        result['images'].append({'index':i,'sha256':x['sha256'],'path':x['path'],'read_ms':read,'experiment':record,'previous':before[i]['experiment']})
        OUT.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
        print(i,record['decision'],record['reason'],round(record['timings_ms']['total']),flush=True)

if __name__=='__main__':main()
