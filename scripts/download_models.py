"""Download pinned RapidAI ONNX models and verify publisher SHA-256."""
import hashlib
from pathlib import Path
import requests

MODELS = {
    'unet.onnx': '0ea48d3a17e35ef5c2e498a5e799566073234d39b1079ca21d9f4fafe73c6d20',
    'cycle_center_net.onnx': 'c4d5fe5f86d08cdde9801e86bbe66436bd9d7d4ebcd5d242906bb6e1873a4551',
    'slanet-plus.onnx': 'd57a942af6a2f57d6a4a0372573c696a2379bf5857c45e2ac69993f3b334514b',
}
ROOT = Path(__file__).resolve().parent.parent / 'models'
ROOT.mkdir(exist_ok=True)
for name, expected in MODELS.items():
    path = ROOT / name
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        url = f'https://www.modelscope.cn/models/RapidAI/RapidTable/resolve/master/{name}'
        with requests.get(url, timeout=(20, 180), stream=True) as response:
            response.raise_for_status()
            tmp = path.with_suffix('.download')
            with tmp.open('wb') as f:
                for chunk in response.iter_content(1024 * 1024):
                    f.write(chunk)
        actual = hashlib.sha256(tmp.read_bytes()).hexdigest()
        if actual != expected:
            tmp.unlink()
            raise ValueError(f'{name}: SHA-256 mismatch: {actual}')
        tmp.replace(path)
    print(name, path.stat().st_size, expected, flush=True)
