"""Diagnostic manual-ROI experiment on one problem receipt, not a benchmark."""
import hashlib
import json
import time
from pathlib import Path

import cv2
import numpy as np
from rapid_table import ModelType, RapidTable, RapidTableInput
from wired_table_rec.main import WiredTableInput, WiredTableRecognition

ROOT = Path(__file__).resolve().parent.parent
digest = '619536759edaa7bc3cb7f9e3dc2e521af723dc0db64cc86fd7d774c33f4f7eac'
image = cv2.imdecode(np.fromfile(str(ROOT / 'data/input' / (digest + '.png')), dtype=np.uint8), 1)
# Manually estimated from the photograph; fixed before all three model runs.
x1, y1, x2, y2 = 175, 505, 690, 1410
crop = image[y1:y2, x1:x2]
out = ROOT / 'reports' / 'roi_diagnostic'
out.mkdir(parents=True, exist_ok=True)
models = {'unet': 'unet.onnx', 'cycle_center_net': 'cycle_center_net.onnx', 'slanet_plus': 'slanet-plus.onnx'}
result = {'input_sha256': digest, 'roi_xyxy': [x1,y1,x2,y2], 'roi_source': 'manual approximate, not ground truth',
          'mode': 'manually provided ROI; native postprocessing, CPU, no OCR', 'models': {}}
for name, filename in models.items():
    path = ROOT / 'models' / filename
    if name == 'slanet_plus':
        engine = RapidTable(RapidTableInput(model_type=ModelType.SLANETPLUS, model_dir_or_path=path, use_ocr=False))
    else:
        engine = WiredTableRecognition(WiredTableInput(model_type=name, model_path=path, use_cuda=False, device='cpu'))
    start = time.perf_counter()
    if name == 'slanet_plus':
        r = engine(crop)
        boxes, logical = r.cell_bboxes[0], r.logic_points[0]
    else:
        r = engine(crop, need_ocr=False)
        boxes, logical = r.cell_bboxes, r.logic_points
    elapsed = (time.perf_counter()-start)*1000
    overlay = image.copy()
    cv2.rectangle(overlay, (x1,y1), (x2,y2), (0,165,255), 2)
    for b in boxes if boxes is not None else []:
        a = np.asarray(b).flatten()
        if len(a)==4:
            xa,ya,xb,yb = a
            pts = np.array([[xa,ya],[xb,ya],[xb,yb],[xa,yb]])
        elif len(a)==8:
            pts = a.reshape(4,2)
        else:
            continue
        pts = pts + [x1,y1]
        cv2.polylines(overlay, [np.round(pts).astype(np.int32)], True, (255,0,255), 1)
    cv2.imencode('.jpg', overlay, [cv2.IMWRITE_JPEG_QUALITY,90])[1].tofile(str(out / f'{name}.jpg'))
    result['models'][name] = {'wall_ms':elapsed, 'cell_count': 0 if boxes is None else len(boxes),
                              'native_boxes_in_roi': None if boxes is None else np.asarray(boxes).tolist(),
                              'native_logic': None if logical is None else np.asarray(logical).tolist(),
                              'model_sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    print(name, result['models'][name]['cell_count'], round(elapsed), flush=True)
(out / 'results.json').write_text(json.dumps(result, ensure_ascii=False, indent=2),encoding='utf-8')
