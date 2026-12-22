"""Download and verify the official PaddlePaddle UVDoc ONNX weights."""
import hashlib
from pathlib import Path
import requests

root = Path(__file__).resolve().parent.parent
path = root / 'models' / 'uvdoc_paddle.onnx'
expected = '54cab30dc2cf347b4f3d6971c833b1c3d84f5ef17280f1f6d15796bff20e63d6'
url = 'https://huggingface.co/PaddlePaddle/UVDoc_onnx/resolve/3bcf535371727d11e783101f79a504c68848aae3/inference.onnx'
if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
    with requests.get(url, stream=True, timeout=(30, 180)) as response:
        response.raise_for_status()
        temp = path.with_suffix('.download')
        with temp.open('wb') as f:
            for chunk in response.iter_content(1024*1024):
                f.write(chunk)
    if hashlib.sha256(temp.read_bytes()).hexdigest() != expected:
        temp.unlink()
        raise ValueError('Model SHA-256 mismatch')
    temp.replace(path)
print(path, path.stat().st_size, expected)
