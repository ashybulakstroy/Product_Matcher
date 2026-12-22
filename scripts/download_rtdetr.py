"""Fetch pinned official PaddlePaddle RT-DETR cell detector and verify SHA-256."""
import hashlib
from pathlib import Path
import requests

dest = Path(__file__).resolve().parent.parent / 'models' / 'rtdetr_wired.onnx'
expected = 'bf5490020512a31f43813d90feadae9526a2c3474ffe807571f2c23594f5958f'
url = 'https://huggingface.co/PaddlePaddle/RT-DETR-L_wired_table_cell_det_onnx/resolve/b2c0720b5fe6f1c0dd40f8a7993a3f28e04252f8/inference.onnx'
if not dest.exists() or hashlib.sha256(dest.read_bytes()).hexdigest() != expected:
    with requests.get(url, stream=True, timeout=(30,180)) as r:
        r.raise_for_status()
        tmp = dest.with_suffix('.download')
        with tmp.open('wb') as f:
            for chunk in r.iter_content(1024*1024):
                f.write(chunk)
    if hashlib.sha256(tmp.read_bytes()).hexdigest() != expected:
        tmp.unlink()
        raise RuntimeError('Downloaded weights have unexpected SHA-256')
    tmp.replace(dest)
print(dest, dest.stat().st_size, expected)
