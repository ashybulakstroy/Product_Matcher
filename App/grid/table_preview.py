"""Post-result display only. The OCR mesh is never modified."""
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter, thread_time

import cv2
import numpy as np


def _low_priority():
    if sys.platform == "win32":
        import ctypes
        # Pseudo-handle -2 identifies only the calling thread.
        if not ctypes.windll.kernel32.SetThreadPriority(ctypes.c_void_p(-2), -1):
            logging.warning("Could not reduce table preview thread priority")


_pool = ThreadPoolExecutor(1, thread_name_prefix="table-preview", initializer=_low_priority)


def _restore(job):
    from .web_adapter import mesh_coordinates
    image = cv2.imread(str(job.directory/"original.png"))
    h, w = image.shape[:2]
    with np.load(job.directory/"grid_mesh.npz") as mesh:
        xs, ys, xy, *_ = mesh_coordinates(mesh["cells"], w, h)
        amount = mesh["amount"] if job.result["geometry"].get("total_state")=="boxed_candidate" else None
    return image, xy[:,:,0].copy(), xy[:,:,1].copy(), xs.tolist(), ys.tolist(), amount


def _box(x,y,u,v):
    return [[x,y],[u,y],[u,v],[x,v]]


def _footer(image, mx, my, xs, amount):
    # The contour runs along the top edge and returns along the bottom.
    top, bottom = np.split(np.asarray(amount, dtype=np.float32), 2)
    displacement = bottom[::-1] - top
    height = round(float(np.median(np.linalg.norm(displacement,axis=1))))
    if not 2 <= height <= min(image.shape[0], 25000000//mx.shape[1]):
        return None, None
    # Continue the final curved grid edge down through the label and amount.
    start = int(np.argmin(abs(mx[-1]-top[0,0])))
    end = int(np.argmin(abs(mx[-1]-top[-1,0])))
    start, end = [min(xs, key=lambda x:abs(x-i)) for i in (start,end)]
    if end<=start:
        return None, None
    order = np.argsort(top[:,0])
    t = np.linspace(0,1,height+1,dtype=np.float32)[1:,None]
    maps = []
    for axis, edge in enumerate((mx[-1],my[-1])):
        offset = np.interp(mx[-1],top[order,0],displacement[order,axis]).astype(np.float32)
        maps.append(edge + t*offset)
    strip = cv2.remap(image,*maps,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    y = mx.shape[0]-1
    return strip, _box(start,y,end,y+height)


def render(source, rows, columns):
    image,mx,my,xs,ys,amount = source
    out = cv2.remap(image,mx,my,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    total = None
    if amount is not None and len(amount)>=4 and len(amount)%2==0:
        strip,total = _footer(image,mx,my,xs,amount)
        if strip is not None:
            out = cv2.vconcat([out,strip])
    fields = {v:k for k,v in columns.items()}
    cells = []
    kinds = {r["row_id"]:r["kind"] for r in rows}
    for j in range(1,len(ys)-1):
        for i in range(len(xs)-1):
            cells.append(dict(row=j,role=fields.get(i,"extra"),kind=kinds.get(j,"product"),
                              box=_box(xs[i],ys[j],xs[i+1],ys[j+1])))
    return out,dict(key="rectified",role="rectified",title="Выпрямленная таблица",
                    subtitle="Grid Maker",width=out.shape[1],height=out.shape[0],
                    cells=cells,totalBox=total,headerBox=_box(0,0,xs[-1],ys[1]),
                    divisions=xs)


def _prepare(job,source):
    start,cpu = perf_counter(),thread_time()
    try:
        restored = source is None
        if restored:
            source = _restore(job)
        result = job.result
        image,asset = render(source,result["rows"],result["geometry"]["columns"])
        ok,encoded = cv2.imencode(".jpg",image,[cv2.IMWRITE_JPEG_QUALITY,95])
        if not ok:
            raise ValueError("JPEG encoding failed")
        (job.directory/"table.jpg").write_bytes(encoded.tobytes())
        asset.update(filename="table.jpg",url=f"/api/jobs/{job.id}/files/table.jpg")
        info = dict(status="done",asset=asset,restored=restored,
                    wall_ms=round((perf_counter()-start)*1000,2),
                    thread_cpu_ms=round((thread_time()-cpu)*1000,2))
        (job.directory/"table_preview.json").write_text(json.dumps(info,ensure_ascii=False),encoding="utf8")
        return info
    except Exception:
        logging.exception("Table preview failed for %s", job.id)
        return dict(status="error")


def schedule(job):
    with job.condition:
        if hasattr(job,"table_future"):
            return
        source = vars(job).pop("table_source",None)
        job.table_future = _pool.submit(_prepare,job,source)


def snapshot(job):
    with job.condition:
        if job.status!="done":
            return dict(status="pending" if job.status in ("queued","processing") else "error")
        if not hasattr(job,"table_future"):
            path = job.directory/"table_preview.json"
            if path.is_file() and (job.directory/"table.jpg").is_file():
                try:
                    return json.loads(path.read_bytes())
                except ValueError:
                    pass
            schedule(job)
        future = job.table_future
    return future.result() if future.done() else dict(status="pending")
