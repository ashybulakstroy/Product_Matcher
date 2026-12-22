"""Explicit backup and rollback; no automatic model promotion."""
import argparse, hashlib, json, os, shutil, tempfile
from pathlib import Path
from datetime import datetime, timezone
ROOT=Path(__file__).resolve().parents[2]

def digest(path):
    with path.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()

def backup(active, folder):
    folder.mkdir(parents=True,exist_ok=True)
    key=digest(active); target=folder/(key+'.onnx')
    if not target.exists():
        with tempfile.NamedTemporaryFile(dir=folder,delete=False) as f: tmp=Path(f.name)
        try:
            shutil.copyfile(active,tmp)
            if digest(tmp)!=key: raise RuntimeError('Source changed during backup')
            os.replace(tmp,target)
        finally: tmp.unlink(missing_ok=True)
    if digest(target)!=key: raise RuntimeError('Invalid backup')
    return target

def rollback(active, folder, source):
    source=source.resolve()
    if source.parent!=folder.resolve() or source.suffix!='.onnx' or digest(source)!=source.stem: raise ValueError('Invalid backup')
    backup(active,folder)
    with tempfile.NamedTemporaryFile(dir=active.parent,delete=False) as f: tmp=Path(f.name)
    try:
        shutil.copyfile(source,tmp)
        if digest(tmp)!=source.stem: raise RuntimeError('Copy verification failed')
        os.replace(tmp,active)
    finally: tmp.unlink(missing_ok=True)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('action',choices=['backup','rollback']); p.add_argument('--source',type=Path); p.add_argument('--confirm',action='store_true'); a=p.parse_args()
    active=ROOT/'models/fastest_grid.onnx'; folder=ROOT/'models/grid_backups'
    if a.action=='backup': print(backup(active,folder))
    else:
        if not a.source or not a.confirm: p.error('Rollback requires --source and --confirm; stop application first')
        rollback(active,folder,a.source); print('Restored',digest(active))
if __name__=='__main__': main()
