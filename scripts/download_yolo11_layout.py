"""Download checksum-pinned author-published DocLayNet YOLO11 checkpoints."""
import hashlib
import tempfile
from pathlib import Path
import requests

root=Path(__file__).resolve().parent.parent/'models/yolo11_doclayout'
root.mkdir(parents=True,exist_ok=True)
base='https://huggingface.co/Armaggheddon/yolo11-document-layout/resolve/354bf9f6eff27ff3a3739b1bf9a4d970d5a88f8a/'
files={'yolo11n_doc_layout.pt':'3629fc7abe8cca55ff490e16cccad7a100cbd814881163258815513e0a37881f',
       'yolo11s_doc_layout.pt':'b52e5d8775b2b6f0463ddab52722b50e4035576bcd5f6f64409e46d051f7c94b',
       'yolo11m_doc_layout.pt':'258c36b6c7e2d96088221aa2d85222cea4b9b9438405708450516cc6d6661c38'}
for name,digest in files.items():
    path=root/name
    if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest()!=digest:
        with tempfile.NamedTemporaryFile(delete=False,suffix='.download') as f:
            tmp=Path(f.name)
            with requests.get(base+name,stream=True,timeout=(30,180)) as res:
                res.raise_for_status()
                for chunk in res.iter_content(1024*1024):f.write(chunk)
        if hashlib.sha256(tmp.read_bytes()).hexdigest()!=digest: raise ValueError(f'Checksum mismatch: {name}')
        path.write_bytes(tmp.read_bytes());tmp.unlink()
    print(name,digest,flush=True)
