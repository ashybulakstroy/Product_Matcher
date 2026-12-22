"""Exploratory table-region detection on the eight original images, CPU only."""
import json
import html
import time
import traceback
from pathlib import Path
import cv2
import numpy as np
from rapid_table_det.inference import TableDetector
from try_models import NAMES

ROOT = Path(__file__).resolve().parent.parent
out = ROOT / 'reports' / 'table_detector'
out.mkdir(parents=True, exist_ok=True)
models = ROOT / 'models' / 'rapid_table_det'
t = time.perf_counter()
det = TableDetector(use_cuda=False, use_dml=False,
                    obj_model_path=str(models/'yolo_obj_det.onnx'),
                    edge_model_type='yolo_edge_det_s', edge_model_path=str(models/'yolo_edge_det_s.onnx'),
                    cls_model_path=str(models/'paddle_cls_det.onnx'))
report = {'engine':'RapidTableDetection 1.0.3', 'mode':'native default: object, edge, orientation; CPU; no OCR',
          'load_ms':(time.perf_counter()-t)*1000,'results':[]}
inventory=json.loads((ROOT/'data/dataset_inventory.json').read_text(encoding='utf-8'))
for name in NAMES:
    item=next(x for x in inventory['images'] if any(s.replace('\\','/').endswith('/'+name) for s in x['sources']))
    im=cv2.imdecode(np.fromfile(str(ROOT/item['path']),dtype=np.uint8),1)
    record={'case':name,'image_sha256':item['sha256']}
    t=time.perf_counter()
    try:
        detections, phases=det(im)
        record.update(status='detected' if detections else 'no_detection', detections=detections,
                      phase_times=phases,wall_ms=(time.perf_counter()-t)*1000)
        vis=im.copy()
        for d in detections:
            pts=np.array([d['lt'],d['rt'],d['rb'],d['lb']],np.int32)
            cv2.polylines(vis,[pts],True,(0,165,255),3)
        filename=item['sha256'][:12]+'.jpg'
        cv2.imencode('.jpg',vis,[cv2.IMWRITE_JPEG_QUALITY,88])[1].tofile(str(out/filename))
        record['overlay']=filename
    except Exception:
        record.update(status='error', error=traceback.format_exc(),wall_ms=(time.perf_counter()-t)*1000)
    report['results'].append(record)
    (out/'results.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(name,record['status'],len(record.get('detections',[])),round(record['wall_ms']),flush=True)
rows=[]
for r in report['results']:
    link=f'<a href="{r["overlay"]}">открыть</a>' if r.get('overlay') else '—'
    rows.append(f'<tr><td>{html.escape(r["case"])}</td><td>{r["status"]}</td><td>{len(r.get("detections",[]))}</td><td>{r["wall_ms"]:.0f}</td><td>{link}</td></tr>')
(out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>Table detector</title><h1>Поиск области таблицы</h1><p>Пробный запуск на CPU без OCR. Оранжевым показана область; правильность не подтверждена. Детектор не строит сетку ячеек.</p><table border="1" cellpadding="5"><tr><th>Фото</th><th>Статус</th><th>Областей</th><th>мс</th><th>Изображение</th></tr>'+''.join(rows)+'</table>',encoding='utf-8')
