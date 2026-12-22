"""Fetch RapidTableDetection weights from its publisher and verify registry digests."""
import hashlib
from pathlib import Path
import requests

root = Path(__file__).resolve().parent.parent / 'models' / 'rapid_table_det'
root.mkdir(parents=True, exist_ok=True)
api = 'https://www.modelscope.cn/api/v1/models/jockerK/TableExtractor/repo/files?Revision=master&Recursive=true'
entries = requests.get(api, timeout=30).json()['Data']['Files']
for name in ('yolo_obj_det.onnx', 'yolo_edge_det_s.onnx', 'paddle_cls_det.onnx'):
    entry = next(e for e in entries if e['Path'] == 'rapid_table_det/models/' + name)
    dest = root / name
    expected = entry['Sha256']
    if not dest.exists() or hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
        url = 'https://www.modelscope.cn/models/jockerK/TableExtractor/resolve/master/' + entry['Path']
        with requests.get(url, stream=True, timeout=(30,180)) as res:
            res.raise_for_status()
            tmp = dest.with_suffix('.download')
            with tmp.open('wb') as f:
                for chunk in res.iter_content(1024*1024):
                    f.write(chunk)
        actual = hashlib.sha256(tmp.read_bytes()).hexdigest()
        if actual != expected:
            tmp.unlink()
            raise ValueError(f'{name}: checksum mismatch')
        tmp.replace(dest)
    print(name, dest.stat().st_size, expected, flush=True)
