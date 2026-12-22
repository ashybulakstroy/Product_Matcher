"""Bind the CPU Grid Maker polygons to the existing web OCR cell interface."""
import sys
from contextlib import ExitStack
from pathlib import Path
from functools import lru_cache
import atexit
import time

import cv2
import numpy as np
from App.geometry.geometry_lab.algorithms import Result

sys.path.insert(0, str(Path(__file__).resolve().parent))
from long_receipt_grid import FairScanPaper, LongReceiptFallback, grid_runner, model, line_mask


@lru_cache(maxsize=1)
def runtime():
    stack = ExitStack()
    solve, detector = stack.enter_context(grid_runner(cpu=True))
    if getattr(detector,'fastest',None) is not None:
        from App.train.memory import template_lookup
        detector.fastest.template_lookup = template_lookup
    atexit.register(stack.close)
    seg, paper = model(), FairScanPaper()
    blank = np.full((256,192,3),255,np.uint8)
    paper.locate(blank)
    detector.table(blank)
    line_mask(seg,blank,448)
    return solve, detector, seg, LongReceiptFallback(paper)


class Curve:
    def __init__(self, points, axis, size):
        order = np.argsort(points[:,axis])
        self.x = points[order,axis] / size - .5
        self.y = points[order,1-axis]
        self.position = float(np.median(self.y))

    def eval(self, value):
        return np.interp(value, self.x, self.y)


def _mapping(cells, xs, ys):
    # Coons patches with shared curved boundaries. Resample by arc length,
    # since the fold tracer places extra vertices close to sharp bends.
    def sample(edge):
        distance = np.r_[0, np.cumsum(np.linalg.norm(np.diff(edge,axis=0),axis=1))]
        return np.stack([np.interp(np.linspace(0,distance[-1],33),distance,v) for v in edge.T],1)
    h,w = ys[-1]+1,xs[-1]+1
    if h*w > 25000000 or max(w,h)>=32767:
        raise ValueError("Слишком большая сетка")
    xy = np.empty((h,w,2),np.float32)
    t = np.linspace(0,1,33)
    u,v = t[None,:,None],t[:,None,None]
    for (j,i),_ in np.ndenumerate(cells[:,:,0,0]):
        p = cells[j,i]
        top,bottom = sample(p[:9]),sample(p[16:25][::-1])
        left,right = sample(p[[0,31,30,29,28,27,26,25,24]]),sample(p[8:17])
        patch = (1-v)*top + v*bottom
        for edge,weight in ((left,1-u),(right,u)):
            patch += weight*(edge[:,None,:] - (1-v)*edge[0] - v*edge[-1])
        x,y = xs[i],ys[j]
        dx,dy = xs[i+1]-x,ys[j+1]-y
        maps = np.indices((dy+1,dx+1),dtype=np.float32)
        xy[y:y+dy+1,x:x+dx+1] = cv2.remap(patch.astype('f'),maps[1]*(32/int(dx)),maps[0]*(32/int(dy)),cv2.INTER_LINEAR)
    return xy


def mesh_coordinates(cells,w,h):
    horizontal = [Curve(p.reshape(-1,2),0,w) for p in [*cells[:,:,:9],cells[-1,:,16:25]]]
    vertical = [Curve(p.reshape(-1,2),1,h) for p in [cells[:,0,[0,31,30,29,28,27,26,25,24]],*cells[:,:,8:17].swapaxes(0,1)]]
    vx,hy = [np.rint([r.position for r in rules]).astype(int) for rules in (vertical,horizontal)]
    if min(np.diff(vx)) < 6 or min(np.diff(hy)) < 6:
        raise ValueError('Слишком узкие ячейки сетки')
    xs,ys = vx-vx[0],hy-hy[0]
    xy = _mapping(cells,xs,ys)
    return xs,ys,xy,vertical,horizontal,vx,hy


def build(image, rectify):
    solve, detector, seg, fallback = runtime()
    result = solve(image, detector, seg, missing_table_fallback=fallback)
    if result['state'] not in ('candidate_supported','visible_part_only') or not result['cells']:
        raise ValueError('Не удалось уверенно построить сетку: '+', '.join(result['reasons']))
    start = time.perf_counter()
    n,c = result['row_count'],result['columns']
    if n<2 or c not in (4,6):
        raise ValueError('Не подтверждены строки или столбцы таблицы')
    cells = np.asarray(result['cells'],float).reshape(n,c,32,2)
    amount = np.asarray(result.get('total_row',{}).get('amount',[]),float).reshape(-1,2)
    for _ in range(result.get('rotation_ccw',0)//90):
        for p in (cells,amount):
            p[...,0],p[...,1] = p[...,1].copy(), image.shape[1]-1-p[...,0]
        image = np.rot90(image)
    image = np.ascontiguousarray(image)
    h,w = image.shape[:2]
    xs,ys,xy,vertical,horizontal,vx,hy = mesh_coordinates(cells,w,h)
    info = dict(source_grid=dict(vertical=vertical,horizontal=horizontal),source_shape=image.shape,
                amount_polygon=amount if result['total_row']['state']=='boxed_candidate' else None)
    mapping = Result('grid_mesh',None,xy[:,:,0].copy(),xy[:,:,1].copy(),xs.tolist(),ys.tolist(),info)
    if rectify:
        rect = mapping
        rect.image = cv2.remap(image,xy,None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
        overlay = rect.image.copy()
        for x in xs:
            cv2.line(overlay,(x,0),(x,ys[-1]),(255,100,0),2)
        for y in ys:
            cv2.line(overlay,(0,y),(xs[-1],y),(255,100,0),2)
    else:
        polygons = list(cells.reshape(-1,32,2))
        if len(amount):
            polygons.append(amount)
        points = np.vstack(polygons)
        x,y = np.maximum(0,points.min(0).astype(int)-16)
        right,bottom = np.minimum([w,h],points.max(0).astype(int)+17)
        crop = image[y:bottom,x:right].copy()
        gy,gx = np.indices(crop.shape[:2],np.float32)
        rect = Result('original_cells',crop,gx+x,gy+y,(vx-x).tolist(),(hy-y).tolist(),
                      dict(info,source_image=image,source_offset=(int(x),int(y)),cell_mesh=mapping))
        overlay = crop.copy()
        cv2.polylines(overlay,[np.rint(p-[x,y]).astype(np.int32) for p in polygons],True,(255,100,0),2,cv2.LINE_AA)
    warnings = [] if result['state']=='candidate_supported' else ['У края кадра построена видимая часть сетки.']
    geometry = dict(method='Grid Maker',rectification=rect.method,warnings=warnings,
                    route=result['route'],routing=result['routing'],state=result['state'],
                    timings_ms=result['timings_ms'],fold_repair=result.get('fold_repair',{}),
                    total_state=result['total_row']['state'],adapter_ms=(time.perf_counter()-start)*1000)
    geometry['line_support'] = [result.get('min_row_support'), result.get('min_column_support')]
    geometry['_training_mesh'] = (cells, amount)
    return image,rect,overlay,geometry

