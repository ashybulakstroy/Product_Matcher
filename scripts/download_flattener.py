"""Download and verify official Flattener 1.1.0 ONNX bundle."""
import hashlib
import tempfile
from pathlib import Path
import requests

base='https://huggingface.co/DevWorld/flattener/resolve/1364689cbf0d695382bdd5e87bb9b071632b74cb/'
root=Path(__file__).resolve().parent.parent/'models/flattener'
root.mkdir(parents=True,exist_ok=True)
files={'dewarp.onnx':'34dae2641b43d1f6a7961b6842517e6d22f4115f711abcc9f0bc9c5c8b7b2604',
       'gate.onnx':'9c2391d02701f59998c6b7f5e878c62e63d714ad9b42e43ccf128108589bf322',
       'orient.onnx':'9632f72031f8d54b4322110a4674f30a1a070d05e29843dcefb4dbbbe65aad69'}
for name,digest in files.items():
    path=root/name
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        with tempfile.NamedTemporaryFile(delete=False,suffix='.download') as f:
            tmp=Path(f.name)
            with requests.get(base+name,stream=True,timeout=(30,180)) as res:
                res.raise_for_status()
                for block in res.iter_content(1024*1024): f.write(block)
        if hashlib.sha256(tmp.read_bytes()).hexdigest()!=digest:
            raise ValueError(f'Checksum mismatch for {name}: {tmp}')
        path.write_bytes(tmp.read_bytes())
        tmp.unlink()
    print(name,digest,flush=True)
res=requests.get(base+'manifest.json',timeout=30);res.raise_for_status()
(root/'manifest.json').write_bytes(res.content)
