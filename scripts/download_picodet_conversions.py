"""Fetch explicitly identified PicoDet conversions from the OAR-OCR release."""
import hashlib
import tempfile
from pathlib import Path
import requests

root=Path(__file__).resolve().parent.parent/'models'
files={'picodet-s_layout_3cls.onnx':'77895ad1aff11d7b4fd94d58454db0a848b90beabfac34a74feaad3956a277ca',
       'picodet_layout_1x_table.onnx':'e62882aa0eedd7aa417e7a1ef0042f1a106a2492f32c2fed492e9b3145c2d1ba'}
for name,digest in files.items():
    dest=root/name
    if not dest.exists() or hashlib.sha256(dest.read_bytes()).hexdigest()!=digest:
        with tempfile.NamedTemporaryFile(delete=False,suffix='.download') as f:
            tmp=Path(f.name)
            with requests.get('https://github.com/GreatV/oar-ocr/releases/download/v0.3.0/'+name,stream=True,timeout=(30,180)) as r:
                r.raise_for_status()
                for block in r.iter_content(1024*1024):f.write(block)
        if hashlib.sha256(tmp.read_bytes()).hexdigest()!=digest: raise ValueError(f'Checksum mismatch {name}')
        dest.write_bytes(tmp.read_bytes());tmp.unlink()
    print(name,digest)
