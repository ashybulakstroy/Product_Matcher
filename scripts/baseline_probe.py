"""Single-image exploratory probe of the copied project-18 geometry function."""
import json
import sys
import time
import traceback
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from App.geometry.service import build_grid

path = Path(sys.argv[1])
image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
if image is None:
    raise ValueError(f'Cannot decode {path}')
start = time.perf_counter()
try:
    grid, overlay, geometry = build_grid(image)
    result = {'status': 'returned', 'duration_ms': (time.perf_counter()-start)*1000,
              'input': str(path), 'method': geometry.get('method'),
              'xs': [float(x) for x in grid.xs], 'ys': [float(y) for y in grid.ys],
              'warning': 'Detector output is not verified ground truth; coordinates may be in rectified space.'}
except Exception:
    result = {'status': 'error', 'duration_ms': (time.perf_counter()-start)*1000,
              'input': str(path), 'error': traceback.format_exc()}
print(json.dumps(result, ensure_ascii=False, indent=2))
