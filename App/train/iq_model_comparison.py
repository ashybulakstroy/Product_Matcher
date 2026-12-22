"""CPU-only paired benchmark on independently annotated held-out photos."""
import json
import math
import statistics
from pathlib import Path
from time import perf_counter
from hashlib import sha256


def valid_box(box):
    return len(box)==4 and all(math.isfinite(v) and 0<=v<=1 for v in box) and box[0]<box[2] and box[1]<box[3]


def score(pred, truth, tolerance=.01, excess=.05):
    if not valid_box(pred):
        return False
    delta = [pred[0]-truth[0], pred[1]-truth[1], truth[2]-pred[2], truth[3]-pred[3]]
    return all(-excess <= v <= tolerance for v in delta)


def compare(active, candidate, manifest, threads=2, repeats=3):
    import cv2
    import numpy as np
    import onnxruntime as ort
    manifest = Path(manifest)
    entries = json.loads(manifest.read_text(encoding='utf-8'))
    if not entries or repeats<1 or threads<1:
        raise ValueError('empty test set or invalid benchmark settings')
    if Path(active).resolve()==Path(candidate).resolve():
        raise ValueError('candidate must differ from active path')
    opts = ort.SessionOptions(); opts.intra_op_num_threads=threads; opts.inter_op_num_threads=1
    sessions = [ort.InferenceSession(str(p), opts, providers=['CPUExecutionProvider']) for p in (active,candidate)]
    for s in sessions:
        s.run(['bounds'], {'image': np.zeros((1,3,224,160),np.float32)})
    rows=[]; seen=set(); times=[[],[]]
    for entry in entries:
        path=manifest.parent / entry['image']; truth=entry['box']
        if not valid_box(truth): raise ValueError(f'invalid annotation: {path}')
        im=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
        if im is None: raise ValueError(f'unreadable image: {path}')
        key=sha256(im).hexdigest()
        if key in seen: raise ValueError(f'duplicate test image: {path}')
        seen.add(key)
        x=np.ascontiguousarray(cv2.resize(im,(160,224)).transpose(2,0,1)[None],dtype=np.float32)/255
        preds=[None,None]
        for r in range(repeats):
            for i in ((0,1) if r%2==0 else (1,0)):
                start=perf_counter(); out=sessions[i].run(['bounds'],{'image':x})[0]; times[i].append((perf_counter()-start)*1000)
                preds[i]=out.reshape(-1).tolist()
        rows.append(dict(image=entry['image'], active_ok=score(preds[0],truth), candidate_ok=score(preds[1],truth), active_box=preds[0], candidate_box=preds[1]))
    return dict(n=len(rows), improved=sum(not r['active_ok'] and r['candidate_ok'] for r in rows),
                regressed=sum(r['active_ok'] and not r['candidate_ok'] for r in rows),
                active_ms=statistics.median(times[0]), candidate_ms=statistics.median(times[1]), rows=rows)
