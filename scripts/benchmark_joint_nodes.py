"""Experimental joint intersection lattice, isolated from the production solver."""
import argparse
import json
import time
import numpy as np
from batch_receipt_grid import (ROOT, cv2, read_image, grid_runner, model,
                                LongReceiptFallback, FairScanPaper)
import fastest_grid as outer
from fast_receipt_grid import grid, pipeline, _screen


def locate(mask, along, across):
    # Seek stroke centres in a band around all predicted crossings at once.
    scores = cv2.boxFilter(mask, cv2.CV_32F, (31, 3), normalize=False)
    offsets = np.arange(-16, 17, dtype=np.float32)
    shape = (*along.shape, len(offsets))
    x = np.broadcast_to(along[..., None], shape).astype('f').reshape(-1, 33)
    y = (across[..., None] + offsets).astype('f').reshape(-1, 33)
    values = cv2.remap(scores, x, y, cv2.INTER_LINEAR)
    best = (values - 15*abs(offsets)).argmax(axis=1)
    return across + offsets[best].reshape(along.shape), values.max(axis=1).reshape(along.shape)


def dense_axis(mask, along, across):
    # Extra control points on the segments between junctions.
    t = np.linspace(0,1,5,endpoint=False)
    positions = (along[:,:-1,None]+np.diff(along,axis=1)[...,None]*t).reshape(len(along),-1)
    positions = np.column_stack((positions,along[:,-1]))
    predicted = (across[:,:-1,None]+np.diff(across,axis=1)[...,None]*t).reshape(len(along),-1)
    predicted = np.column_stack((predicted,across[:,-1]))
    offsets = np.arange(-6,7,dtype='f')
    x = np.broadcast_to(positions[...,None],(*positions.shape,13)).astype('f')
    y = (predicted[...,None]+offsets).astype('f')
    weights = cv2.remap(mask,x.reshape(-1,13),y.reshape(-1,13),cv2.INTER_LINEAR)
    shift = (weights @ offsets) / np.maximum(1,weights.sum(1))
    shift = shift.reshape(predicted.shape)
    shift[:,::5] = 0
    return positions,predicted+shift


def lattice(horizontal, vertical, hc, vc, dense):
    rails = sorted((x,y,w,h) for x,y,w,h in map(cv2.boundingRect,vc)
                   if w >= .49*len(horizontal) and w >= 2*h)
    if len(rails) != 5:
        return
    rails.sort(key=lambda r:r[1])
    xs = np.array([y+(h-1)/2 for x,y,w,h in rails])
    rows = sorted((y+(h-1)/2,x,x+w-1) for x,y,w,h in map(cv2.boundingRect,hc)
                  if w > .76*(xs[-1]-xs[0]) and w >= 2*h)
    if len(rows) < 3:
        return
    ys = np.array([r[0] for r in rows])
    x, y = np.meshgrid(xs, ys)
    nx, vx = locate(vertical, y, x)
    ny, vy = locate(horizontal, x, y)
    # Infer missing edge nodes from neighbouring supported intersections.
    for i in range(len(rows)):
        ok = vy[i] >= 255*6
        if ok.sum() < 3:
            return
        if not ok.all():
            ny[i,~ok] = np.interp(xs[~ok],xs[ok],ny[i,ok])
    for i in range(5):
        ok = vx[:,i] >= 255*6
        if ok.sum() < 2:
            return
        if not ok.all():
            nx[~ok,i] = np.interp(ys[~ok],ys[ok],nx[ok,i])
    if np.any(np.diff(nx,axis=1)<4) or np.any(np.diff(ny,axis=0)<5):
        return
    rx,ry = dense_axis(horizontal,nx,ny) if dense else (nx,ny)
    cy,cx = dense_axis(vertical,ny.T,nx.T) if dense else (ny.T,nx.T)
    rr = [grid.Rule(0,rx[i],ry[i],l,r,source='joint_nodes')
          for i,(_,l,r) in enumerate(rows)]
    cc = [grid.Rule(1,cy[j],cx[j],x,x+w-1,source='joint_nodes')
          for j,(x,_,w,_) in enumerate(rails)]
    return grid.select_rules(rr,cc,horizontal.shape,set())


def candidate(image,tables,audit,*,rail_bounds=None,dense=False):
    roi,edges = pipeline.area_for_table(image,tables[0])
    x,y,u,v = roi
    audit['decision'] = 'shape_or_edge'
    if edges or u <= x or not .38 < (v-y)/(u-x) < 2.6:
        return
    masks,audit['decision'] = _screen(image[y:v,x:u],rail_bounds,reuse=True)
    if masks is None:
        return
    h,v,hc,vc,gray = masks
    fit = lattice(h,v,hc,vc,dense)
    audit['decision'] = 'node_failed'
    if not fit:
        return
    rows,rails,_,error = fit
    rows,rails = grid.refine(gray,0,h.shape,rows,rails)
    rows = grid.recover_rows(gray,0,h.shape,rows,rails)
    result = pipeline.blank_result()
    result.update(roi=roi,route='geometry',receipt_length='unknown')
    pipeline._finalize_grid(result,rows,rails,h.shape,roi,0,error,[])
    if result['state'] != 'candidate_supported':
        return
    result['total_row'] = pipeline.total_row(image,result)
    if result['total_row']['state'] == 'boxed_candidate':
        audit['decision'] = 'joint_nodes'
        return result


def dense_candidate(*args, **kwargs):
    return candidate(*args, **kwargs, dense=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dense',action='store_true')
    dense = parser.parse_args().dense
    trial = dense_candidate if dense else candidate
    paths = sorted((ROOT/'data/input').glob('WhatsApp*.jpeg'))
    base = outer._candidate
    records = []
    seg = model()
    paper = LongReceiptFallback(FairScanPaper())
    with grid_runner() as (solve,det):
        blank = np.zeros((640,480,3),np.uint8)
        det.table(blank)
        det.fastest.solve(blank)
        for run in range(2):
            for i,path in enumerate(paths):
                pair = {}
                for fn in ((base,trial) if (i+run)%2 else (trial,base)):
                    outer._candidate = fn
                    try:
                        start = time.perf_counter()
                        image = read_image(path)
                        decoded = time.perf_counter()
                        r = solve(image,det,seg,missing_table_fallback=paper)
                        end = time.perf_counter()
                    finally:
                        outer._candidate = base
                    assert not det.fastest_error,det.fastest_error
                    pair[fn] = r
                    records.append(dict(file=path.name,run=run,key=fn.__name__,
                                        total=(end-start)*1000,core=(end-decoded)*1000,
                                        route=r['routing']['fastest_decision'],rows=r.get('row_count')))
                a,b = pair[base],pair[trial]
                diff = [k for k in ('state','row_count','columns','cells','total_row','roi')
                        if a.get(k)!=b.get(k)]
                x,y = np.array(a['cells']),np.array(b['cells'])
                delta = float(abs(x-y).max()) if x.size and x.shape==y.shape else None
                for row in records[-2:]:
                    row.update(diff=diff,max_px=delta)
                print(i,b['routing']['fastest_decision'],a.get('row_count'),b.get('row_count'),delta,diff)
    for fn in (base,trial):
        for key in ('total','core'):
            values = [r[key] for r in records if r['key']==fn.__name__]
            print(fn.__name__,key,np.percentile(np.reshape(values,(2,-1)).mean(0),[50,95]).round(2))
    (ROOT/'reports').mkdir(exist_ok=True)
    (ROOT/'reports'/('joint_nodes_dense_wa.json' if dense else 'joint_nodes_wa.json')).write_text(json.dumps(records,indent=2))


if __name__ == '__main__':
    main()
