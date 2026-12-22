"""Fetch the explicitly requested third-party PP-DocLayout-S ONNX conversion."""
import hashlib
import tempfile
from pathlib import Path
import requests

ROOT=Path(__file__).resolve().parent.parent
path=ROOT/'models/pp_doclayout_s_stefanj0.onnx'
digest='33688dbee1c23e34b81777e97cb428eb40f24b242c02b5f623484959e830aec8'
url='https://huggingface.co/stefanj0/PP-DocLayout-S-ONNX/resolve/7e851b9e5ad66613d7318a3213ab3336ebe0a514/pp_doclayout_s.onnx'
if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
    with tempfile.NamedTemporaryFile(delete=False,suffix='.download') as f:
        tmp=Path(f.name)
        with requests.get(url,stream=True,timeout=(30,180)) as r:
            r.raise_for_status()
            for block in r.iter_content(1024*1024):f.write(block)
    if hashlib.sha256(tmp.read_bytes()).hexdigest()!=digest:
        raise ValueError(f'checksum mismatch: {tmp}')
    path.write_bytes(tmp.read_bytes())
    tmp.unlink()
print(path,digest)
