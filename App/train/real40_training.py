"""Confirmed product-name crops, independent CPU training and explicit promotion."""
import base64
from contextlib import contextmanager, closing
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import sqlite3
import subprocess
import sys
import threading
import uuid

import cv2
import numpy as np

from App.config import ROOT
from App.ocr import real40 as ocr


def _hash(image):
    return hashlib.sha256(image.tobytes()).hexdigest()


def _samples(folder):
    from App.ocr.text_selective import segments
    receipt=json.loads((folder/'receipt.json').read_text('utf-8-sig'))
    image=cv2.imread(str(folder/'original.png'))
    if image is None:
        raise ValueError('Нет исходной фотографии.')
    result={}
    for row in receipt['rows']:
        if row['kind']!='product':
            continue
        cell=row['cells']['name']
        box=np.asarray(cell.get('source_bbox') or [],np.float32)
        if box.shape!=(4,2):
            continue
        x,y,x1,y1=cell['bbox']
        w,h=int(x1-x),int(y1-y)
        if not (4<w<=6000 and 4<h<=3000):
            continue
        matrix=cv2.getPerspectiveTransform(box,np.float32([[0,0],[w,0],[w,h],[0,h]]))
        roi=cv2.warpPerspective(image,matrix,(w,h))
        bands,_=segments(roi)
        for i,(a,b) in enumerate(bands):
            line=roi[a:b]
            key=f"{row['row_id']}.{i+1}"
            result[key]=(line,cv2.imencode('.png',line)[1].tobytes())
    if not result:
        raise ValueError('Не удалось выделить строки товаров на этом фото.')
    return _hash(image),result


@contextmanager
def _db(path):
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('CREATE TABLE IF NOT EXISTS labels(photo TEXT, line TEXT, role TEXT, image BLOB, label TEXT, job TEXT, PRIMARY KEY(photo,line))')
        yield db


class Training:
    def __init__(self,root):
        self.root=Path(root)
        self.db=self.root/'real40.sqlite'
        self.lock=threading.RLock()
        self.state={'phase':'idle'}
        self.pending=None

    def status(self):
        with self.lock,_db(self.db) as db:
            counts={r:dict(lines=n,photos=m) for r,n,m in db.execute(
                'SELECT role,count(*),count(distinct photo) FROM labels GROUP BY role')}
            return dict(**self.state,counts=counts,active=ocr.current_dir().name,
                        enabled=ocr.enabled(),available=(ocr.current_dir()/'real.onnx').is_file())

    def examples(self,job):
        if not all(p.is_file() for p in (ocr.current_dir()/'real.onnx', ocr.BASE/'verify.onnx', ocr.BASE/'chars.json')):
            raise ValueError('Для разметки установите файлы Real40.')
        if not re.fullmatch('[a-f0-9]{32}',job):
            raise ValueError('Некорректный ID задания.')
        folder=self.root/job
        photo,samples=_samples(folder)
        with _db(self.db) as db:
            saved={k:(role,t) for k,role,t in db.execute('SELECT line,role,label FROM labels WHERE photo=?',(photo,))}
        lines=list(samples.values())
        pred=[]
        for i in range(0,len(lines),12):
            pred.extend(map(ocr.restore,ocr.infer([a for a,_ in lines[i:i+12]])[0]))
        return dict(photo=photo,role=next(iter(saved.values()),('train',))[0],lines=[
            dict(key=k,image=base64.b64encode(blob).decode(),text=saved[k][1] if k in saved else t,
                 checked=k in saved) for (k,(_,blob)),t in zip(samples.items(),pred)])

    def save(self,body):
        job=body.get('job')
        role=body.get('role')
        values=body.get('labels')
        if (not isinstance(job,str) or not re.fullmatch('[a-f0-9]{32}',job)
                or role not in ('train','control') or not isinstance(values,dict)):
            raise ValueError('Проверьте параметры разметки.')
        photo,lines=_samples(self.root/job)
        if photo!=body.get('photo'):
            raise ValueError('Фото изменилось. Загрузите строки повторно.')
        alphabet=set(json.loads((ocr.BASE/'chars.json').read_text()))
        data=[]
        for key,text in values.items():
            if key not in lines or not isinstance(text,str) or not text.strip() or len(text)>150:
                raise ValueError('Нужна точная подпись для каждой отмеченной строки.')
            text=text.strip()
            invalid=set(text)-alphabet
            if invalid:
                raise ValueError(f'Строка {key}. Вне алфавита модели — '+repr(''.join(sorted(invalid))))
            data.append((photo,key,role,lines[key][1],text,job))
        with self.lock,_db(self.db) as db:
            if self.state['phase']=='running':
                raise ValueError('Дождитесь завершения обучения.')
            active=ocr.current_dir()/'train.json'
            meta=json.loads(active.read_text()) if active.exists() else {}
            if role=='control' and (photo in meta.get('photos',[]) or job in meta.get('jobs',[])):
                raise ValueError('Это фото уже участвовало в обучении.')
            if role=='train' and (self.root/job/'grid_training.json').exists():
                meta=json.loads((self.root/job/'grid_training.json').read_text('utf-8-sig'))
                if meta.get('held_out'):
                    raise ValueError('Контрольное фото можно сохранить только для проверки.')
            db.execute('DELETE FROM labels WHERE photo=?',(photo,))
            db.executemany('INSERT INTO labels VALUES (?,?,?,?,?,?)',data)
            self.discard()
            self.state={'phase':'saved','message':f'Сохранено строк — {len(data)}.'}

    def discard(self):
        if self.pending:
            for file in ('real.onnx','real.pt','train.json'):
                (self.pending/file).unlink(missing_ok=True)
            self.pending.rmdir()
            self.pending=None

    def start(self):
        with self.lock:
            info=self.status()
            if info['phase']=='running':
                raise ValueError('Обучение уже запущено.')
            if not (ocr.current_dir()/'real.pt').is_file():
                raise ValueError('Для дообучения нужны исходные веса Real40 (real.pt).')
            if not all(info['counts'].get(r) for r in ('train','control')):
                raise ValueError('Отметьте строки на разных фото для обучения и проверки.')
            self.discard()
            self.pending=ocr.BASE/uuid.uuid4().hex
            self.pending.mkdir()
            self.state={'phase':'running','message':'Обучение на CPU · 4 потока'}
            threading.Thread(target=self._worker,daemon=True).start()

    def _worker(self):
        try:
            env=dict(os.environ,OMP_NUM_THREADS='4',OPENBLAS_NUM_THREADS='1')
            proc=subprocess.run([sys.executable,'-m','App.train.real40_worker',str(self.db),
                                 str(ocr.current_dir()),str(self.pending)],cwd=ROOT,env=env,
                                capture_output=True,text=True,encoding='utf8',errors='replace',
                                creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0),check=False)
            if proc.returncode:
                logging.error('Real40 training failed %s',proc.stderr[-3000:])
                raise RuntimeError('Ошибка обучения. Проверьте журнал сервера и зависимости.')
            metrics=json.loads(proc.stdout.splitlines()[-1])
            with self.lock:
                accepted=metrics['accepted']
                if not accepted:self.discard()
                self.state=dict(phase='ready' if accepted else 'rejected',metrics=metrics,
                                message='Готово к применению.' if accepted else 'Нет улучшения без регрессий. Сохранена текущая модель.')
        except Exception as exc:
            with self.lock:
                self.state=dict(phase='error',message=str(exc))
                self.discard()

    def apply(self):
        with self.lock,ocr.LOCK:
            if not self.pending or self.state['phase']!='ready':
                raise ValueError('Нет проверенной модели для применения.')
            model=ocr.load_session(self.pending/'real.onnx')
            _,verify,chars=ocr.sessions()
            pointer=ocr.BASE/'active.txt'
            tmp=pointer.with_suffix('.tmp')
            tmp.write_text(self.pending.name)
            os.replace(tmp,pointer)
            ocr._sessions=(model,verify,chars)
            self.pending=None
            self.state.update(phase='applied',message='Модель включена для новых чеков.')
