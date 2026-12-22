"""Compare long-receipt routes with sequential Python, including the reserve path."""
import argparse
import json
from pathlib import Path
import time

from batch_receipt_grid import ROOT, np, cv2, grid_runner, model, read_image, FairScanPaper, LongReceiptFallback
import fastest_grid as outer
from fastest_grid import grid, pipeline

ARCHIVE = Path('C:/Work/Prj_36_OCR2/data/output')
FIELDS = ('state','reasons','row_count','columns','roi','frame_edges','route','cells','rules','total_row')


def bands(im, e, seg, audit):
    roi, edges = pipeline.area_for_table(im, dict(xyxy=e))
    x,y,u,v = roi
    if edges or u <= x:
        return
    gray = cv2.cvtColor(im[y:v,x:u],cv2.COLOR_BGR2GRAY)
    w = 448
    h = round(w*(v-y)/(u-x))
    g = cv2.resize(gray,(w,h))
    ink = cv2.adaptiveThreshold(g,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,17,6)
    left,right = np.rint((e[[0,2]]-x)*w/(u-x)).astype(int)
    ink[:,:max(0,left-6)] = 0
    ink[:,right+6:] = 0
    vertical = np.zeros_like(g)
    horizontal = np.zeros_like(g)
    # Overlap bands by the morphology radius. Bridge small breaks inside each band.
    cuts = np.linspace(0,h,1+max(2,round(h/(.65*w))),dtype=int)
    trouble = []
    for lo,hi in zip(cuts,cuts[1:]):
        start = max(0,lo-48)
        stop = min(h,hi+48)
        tile = ink[start:stop]
        vt = cv2.dilate(tile,np.ones((1,3),np.uint8))
        vt = cv2.morphologyEx(vt,cv2.MORPH_CLOSE,np.ones((9,1),np.uint8))
        vt = cv2.morphologyEx(vt,cv2.MORPH_OPEN,np.ones((45,1),np.uint8))
        ht = outer._strokes(tile)
        sl = slice(lo-start,hi-start)
        vertical[lo:hi],horizontal[lo:hi] = vt[sl],ht[sl]
        supported = (vt[sl]!=0).mean(0)>.55
        n = np.count_nonzero(np.diff(np.r_[False,supported].astype(int))==1)
        if n!=5 or (ht[sl]!=0).mean(1).max()<.55:
            trouble.append((lo,hi))
    audit['bands'] = len(cuts)-1
    audit['weak'] = len(trouble)
    if seg is not None and trouble:
        # Correct only the weakest regions, retaining context at both seams.
        for lo,hi in trouble:
            start,stop = max(0,lo-64),min(h,hi+64)
            crop = im[y+round(start*(v-y)/h):y+round(stop*(v-y)/h),x:u]
            mask,_ = grid.line_mask(seg,crop,320)
            part = cv2.resize(mask,(w,stop-start),interpolation=cv2.INTER_NEAREST)[lo-start:hi-start]
            vertical[lo:hi] = (part==2).astype('uint8')*255
            horizontal[lo:hi] = (part==1).astype('uint8')*255
    horizontal[vertical!=0] = 0
    fit = grid.select_rules(grid.mask_rules(horizontal!=0,0),grid.mask_rules(vertical!=0,1),g.shape,set())
    if not fit or len(fit[1])!=5:
        return
    rows, rails, center, error = fit
    rows, rails = grid.refine(gray,0,g.shape,rows,rails)
    rows = grid.recover_rows(gray,0,g.shape,rows,rails)
    gaps = np.diff([row.at(center) for row in rows])
    if len(gaps)>4 and gaps.max()>1.75*np.median(gaps):
        return
    r = pipeline.blank_result()
    r.update(roi=roi,route='geometry',receipt_length='unknown')
    pipeline._finalize_grid(r,rows,rails,g.shape,roi,0,error,edges)
    if r['state']!='candidate_supported' or r['min_row_support']<.5:
        return
    limits = np.array(r['cells']).reshape(-1,2)[:,1]
    if max(abs(np.array([limits.min(),limits.max()])-e[[1,3]]))>.55*np.ptp(limits)/r['row_count']:
        return
    r['total_row'] = pipeline.total_row(im,r)
    if r['total_row']['state']=='boxed_candidate':
        audit['accepted'] = True
        return r


def main(group):
    if group=='wa':
        paths = [(p.name,p,False) for p in sorted((ROOT/'data/input').glob('WhatsApp*.jpeg'))]
    else:
        data = json.loads((ROOT/'reports/long_perf85.json').read_text())
        paths = [(r['id'],ARCHIVE/r['file'],r['long']) for r in data if group=='all' or r['long']]
    seg = model()
    fallback = LongReceiptFallback(FairScanPaper())
    original = outer.repair
    results = []
    with grid_runner() as (solve,det):
        blank = np.zeros((640,480,3),np.uint8)
        det.table(blank)
        det.fastest.solve(blank)
        print(det.backend)
        for repeat in range(2 if group=='wa' else 1):
            for i,(idx,path,long) in enumerate(paths):
                pair = {}
                modes = ['base','overlap'] if group=='all' else ['base','overlap','bands','local']
                for mode in modes[::1-2*((i+repeat)%2)]:
                    info = dict(id=idx,long=long,mode=mode,run=repeat)
                    def trial(im,e,fragmented):
                        if fragmented and e[3]-e[1]>1.75*(e[2]-e[0]):
                            return bands(im,e,seg if mode=='local' else None,info)
                        return original(im,e,fragmented)
                    outer.repair = trial if mode in ('bands','local') else original
                    try:
                        t = time.perf_counter()
                        im = read_image(path)
                        u = time.perf_counter()
                        r = solve(im,det,seg,missing_table_fallback=fallback,direct_long=False,overlap_long=mode=='overlap')
                        end = time.perf_counter()
                    finally:
                        outer.repair = original
                    assert not det.fastest_error,det.fastest_error
                    info.update(ms=(end-t)*1000,core=(end-u)*1000,rows=r.get('row_count'),
                                route=r['route'],decision=r['routing']['decision'],
                                active=r['routing'].get('picodet_overlapped',False))
                    pair[mode] = (info,r)
                base = pair['base'][1]
                for info,r in pair.values():
                    info['diff'] = [k for k in FIELDS if base.get(k)!=r.get(k)]
                    results.append(info)
                    if info['active'] or group=='long' or info['diff']:
                        print(idx,info['mode'],round(info['ms'],1),info['rows'],info.get('weak'),info.get('accepted'),info['diff'])
    (ROOT/'reports').mkdir(exist_ok=True)
    (ROOT/'reports'/f'long_routes_{group}.json').write_text(json.dumps(results,indent=2))
    for mode in modes:
        a = [r for r in results if r['mode']==mode]
        print(mode,len(a),sum(bool(r['diff']) for r in a),np.percentile([r['ms'] for r in a],[50,95]).round(1))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('group',choices=['wa','long','all'])
    main(parser.parse_args().group)
