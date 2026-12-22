"""Reproducible CPU-only exploratory native model runs; no ground-truth claims."""
import argparse
import hashlib
import html
import json
import os
import platform
import statistics
import time
import traceback
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
import cv2
import numpy as np
import onnxruntime as ort
from rapid_table import ModelType, RapidTable, RapidTableInput
from wired_table_rec.main import WiredTableInput, WiredTableRecognition

ROOT = Path(__file__).resolve().parent.parent
NAMES = ['receipt_short_51040.jpg', 'receipt_fold_36981.jpg', 'receipt_long_grid.png',
         'receipt_29464.jpg', 'receipt_32596.jpg', 'receipt_six_columns.jpg',
         'receipt_2142830460.jpg', 'receipt_2142830502.jpg']
MODEL_FILES = {'unet': 'unet.onnx', 'cycle_center_net': 'cycle_center_net.onnx',
               'slanet_plus': 'slanet-plus.onnx'}

def run():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', nargs='+', default=list(MODEL_FILES), choices=list(MODEL_FILES))
    args = parser.parse_args()
    output = ROOT / 'reports' / 'exploratory'
    output.mkdir(parents=True, exist_ok=True)
    inventory = json.loads((ROOT / 'data/dataset_inventory.json').read_text(encoding='utf-8'))
    selected = []
    for name in NAMES:
        matches = [x for x in inventory['images'] if any(s.replace('\\', '/').endswith('/'+name) for s in x['sources'])]
        if len(matches) != 1:
            raise RuntimeError(f'Expected one source for {name}, got {len(matches)}')
        selected.append((name, matches[0]))
    report = {'purpose': 'exploratory, not accuracy benchmark', 'ocr': False, 'input_mode': 'original',
              'providers_available': ort.get_available_providers(), 'python': platform.python_version(),
              'warmup': False, 'cases': [], 'models': {}}
    for model in args.models:
        model_path = ROOT / 'models' / MODEL_FILES[model]
        model_sha = hashlib.sha256(model_path.read_bytes()).hexdigest()
        t = time.perf_counter()
        try:
            if model == 'slanet_plus':
                engine = RapidTable(RapidTableInput(model_type=ModelType.SLANETPLUS,
                                    model_dir_or_path=model_path, use_ocr=False))
            else:
                engine = WiredTableRecognition(WiredTableInput(model_type=model, model_path=model_path, use_cuda=False, device='cpu'))
            report['models'][model] = {'sha256': model_sha, 'load_ms': (time.perf_counter()-t)*1000}
        except Exception:
            report['models'][model] = {'sha256': model_sha, 'load_error': traceback.format_exc()}
            continue
        for name, item in selected:
            path = ROOT / item['path']
            img = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
            record = {'model': model, 'case': name, 'sha256': item['sha256']}
            t = time.perf_counter()
            try:
                if model == 'slanet_plus':
                    result = engine(img)
                    boxes = result.cell_bboxes[0]
                    logical = result.logic_points[0]
                else:
                    result = engine(img, need_ocr=False)
                    boxes, logical = result.cell_bboxes, result.logic_points
                record['wall_ms'] = (time.perf_counter()-t)*1000
                record['status'] = 'returned_cells' if boxes is not None and len(boxes) else 'no_cells'
                record['native_boxes'] = None if boxes is None else np.asarray(boxes).tolist()
                record['native_logic'] = None if logical is None else np.asarray(logical).tolist()
                record['cell_count'] = 0 if boxes is None else len(boxes)
                overlay = img.copy()
                if boxes is not None:
                    for b in boxes:
                        a = np.asarray(b).flatten()
                        if len(a) == 4:
                            x1,y1,x2,y2 = a
                            points = np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]])
                        elif len(a) == 8:
                            points = a.reshape(4,2)
                        else:
                            continue
                        cv2.polylines(overlay, [np.round(points).astype(np.int32)], True, (255,0,255), max(1, round(img.shape[1]/900)))
                image_name = f'{model}_{item["sha256"][:12]}.jpg'
                cv2.imencode('.jpg', overlay, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(output / image_name))
                record['overlay'] = image_name
            except Exception:
                record.update(status='error', wall_ms=(time.perf_counter()-t)*1000, error=traceback.format_exc())
            report['cases'].append(record)
            print(model, name, record['status'], round(record['wall_ms']), record.get('cell_count'), flush=True)
            (output / 'results.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    rows = []
    for r in report['cases']:
        pic = f'<a href="{html.escape(r["overlay"])}">визуализация</a>' if r.get('overlay') else '—'
        rows.append(f'<tr><td>{html.escape(r["case"])}</td><td>{html.escape(r["model"])}</td><td>{r["status"]}</td><td>{r.get("cell_count", "—")}</td><td>{r["wall_ms"]:.0f}</td><td>{pic}</td></tr>')
    page = '<!doctype html><meta charset="utf-8"><title>Exploratory models</title><h1>Пробные запуски на CPU без OCR</h1><p>Оригинальное изображение; единичные измерения без прогрева. Найденные ячейки не подтверждены и не являются оценкой точности. Фиолетовый — предсказания модели.</p><table border="1" cellpadding="5"><tr><th>Чек</th><th>Модель</th><th>Результат</th><th>Ячеек</th><th>мс</th><th>Файл</th></tr>' + ''.join(rows) + '</table>'
    (output / 'index.html').write_text(page, encoding='utf-8')

if __name__ == '__main__':
    run()
