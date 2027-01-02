"""Isolated four-thread training worker. Never writes the active model."""
import json
import copy
from pathlib import Path
import random
import re
import sqlite3
import sys
from time import perf_counter

import cv2
import numpy as np
from rapidfuzz.distance import Levenshtein
import torch
from torch import nn
from App.ocr import real40
from App.train.critical_ctc import article_tokens, critical_ctc, critical_key


class Context(nn.Module):
    def __init__(self):
        super().__init__()
        self.block=nn.Sequential(nn.Conv2d(192,320,(1,5),padding=(0,2)),nn.ReLU(),
                                 nn.Conv2d(320,192,(1,5),padding=(0,2)))

    def forward(self,x):
        return x+self.block(x)


def build(count):
    layers=[]
    for a,b,stride in [(1,32,2),(32,64,2),(64,96,(2,1)),(96,128,(2,1)),(128,160,(2,1))]:
        layers.extend([nn.Conv2d(a,b,3,stride,(0,1) if b==160 else 1,bias=False),
                       nn.BatchNorm2d(b),nn.ReLU()])
    return nn.Sequential(*layers,nn.Conv2d(160,192,(1,3),padding=(0,1)),nn.ReLU(),Context(),nn.Conv2d(192,count,1))


def prepare(img):
    h,w=img.shape[:2]
    gray=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY)
    lo,hi,_,_=cv2.minMaxLoc(gray)
    active=np.flatnonzero(gray.min(0)<hi-.36*(hi-lo))
    if len(active):w=min(w,int(active[-1]+h*.5+1))
    width=max(8,round(34*w/h*random.uniform(.98,1.02)))
    data=cv2.resize(gray[:,:w],(width,40)).astype(np.float32)
    data=(data.max()-data)/max(1,data.max()-data.min())
    return np.clip((data-random.uniform(.07,.14))*1.22,0,1)


def evaluate(session,samples,chars,benchmark=False):
    images=[x for x,_ in samples]
    def run():
        return real40.fast(session,chars,images,list(range(len(images))))
    out=run()
    times=[]
    for _ in range(5 if benchmark else 0):
        t=perf_counter()
        run()
        times.append(1000*(perf_counter()-t)/len(out))
    truth=[s for _,s in samples]
    err=[Levenshtein.distance(s,t) for s,t in zip(truth,out)]
    return dict(lines=len(out),edits=sum(err),exact=err.count(0),
                articles=sum(article_tokens(s)!=article_tokens(t) for s,t in zip(truth,out)),
                critical=[i for i,(s,t) in enumerate(zip(truth,out))
                          if critical_key(s)!=critical_key(t)],
                digits=sum(re.findall(r'\d+',s)!=re.findall(r'\d+',t) for s,t in zip(truth,out)),
                diameter=sum(re.findall(r'Ø\s*\d*',s)!=re.findall(r'Ø\s*\d*',t) for s,t in zip(truth,out)),
                ms=round(float(np.median(times)),3) if times else 0)


class ValidationSession:
    def __init__(self,model):
        self.model=model

    @torch.inference_mode()
    def run(self,_,inputs):
        return [self.model(torch.from_numpy(inputs['line'])).numpy()]


def eligible(before,after):
    return (after['edits']<before['edits'] and after['exact']>=before['exact']
            and not after['critical']
            and after['ms']<=max(5,before['ms']))


def mine_errors(session, train, chars):
    """Only resample labelled training lines. Never infer targets from OCR."""
    errors = []
    for start in range(0, len(train), 32):
        batch = train[start:start+32]
        readings = real40.fast(session, chars, [img for img,_ in batch], list(range(len(batch))))
        for index, ((_,ids), text) in enumerate(zip(batch, readings), start):
            label = ''.join(chars[i] for i in ids)
            if label != text:
                errors.append((index, critical_key(label) != critical_key(text)))
    return dict(errors)


def main(db,source,dest):
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
    torch.manual_seed(42)
    random.seed(42)
    chars=json.loads((real40.BASE/'chars.json').read_text())
    train,control=[],[]
    photos=set()
    replay=[]
    with sqlite3.connect(db) as conn:
        if conn.execute("SELECT photo FROM labels WHERE role='control' INTERSECT SELECT photo FROM labels WHERE role!='control'").fetchone():
            raise ValueError('Control photo also used for training')
        for photo,role,blob,label in conn.execute('SELECT photo,role,image,label FROM labels ORDER BY photo,line'):
            image=cv2.imdecode(np.frombuffer(blob,np.uint8),cv2.IMREAD_COLOR)
            if role=='control':
                control.append((image,label))
            else:
                photos.add(photo)
                (replay if role=='replay' else train).append((image,[chars.index(c) for c in label]))
    assert train and control
    model=build(len(chars))
    model.load_state_dict(torch.load(source/'real.pt',map_location='cpu',weights_only=True))
    model.eval()
    for param in model[:15].parameters():param.requires_grad_(False)
    optimizer=torch.optim.AdamW(model[15:].parameters(),lr=.000008)
    validation=ValidationSession(model)
    baseline=evaluate(validation,control,chars)
    errors=mine_errors(validation,train,chars)
    hard=[train[i] for i in errors]
    weights=[2 if critical else 1 for critical in errors.values()]
    best=None
    best_key=None
    for epoch in range(16):
        epoch_data=train.copy()
        if hard:
            epoch_data.extend(random.choices(hard,weights=weights,k=min(len(hard),max(1,len(train)//3))))
        epoch_data.extend(random.sample(replay,min(len(replay),len(epoch_data))))
        random.shuffle(epoch_data)
        for pos in range(0,len(epoch_data),8):
            batch=epoch_data[pos:pos+8]
            arrays=[prepare(img) for img,_ in batch]
            width=((max(a.shape[1] for a in arrays)+15)//16)*16
            inputs=np.zeros((len(batch),1,40,width),np.float32)
            for j,a in enumerate(arrays):inputs[j,0,:,:a.shape[1]]=a
            y=model(torch.from_numpy(inputs)).squeeze(2).permute(2,0,1)
            loss=critical_ctc(y,[ids for _,ids in batch],chars)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),2.)
            optimizer.step()
        score=evaluate(validation,control,chars)
        key=(score['edits'],-score['exact'])
        if eligible(baseline,score) and (best_key is None or key<best_key):
            best_key=key
            best=copy.deepcopy(model.state_dict())
    if best is not None:
        model.load_state_dict(best)
    torch.save(model.state_dict(),dest/'real.pt')
    torch.onnx.export(model,torch.zeros(1,1,40,320),str(dest/'real.onnx'),opset_version=17,
                      input_names=['line'],dynamic_axes={'line':{0:'batch',3:'width'}},dynamo=False)
    torch.set_num_threads(2)
    before=evaluate(real40.load_session(source/'real.onnx'),control,chars,True)
    after=evaluate(real40.load_session(dest/'real.onnx'),control,chars,True)
    accepted=eligible(before,after)
    for result in (before,after):
        result.pop('critical')
    meta=json.loads((source/'train.json').read_text()) if (source/'train.json').exists() else {}
    meta.update(photos=sorted(photos.union(meta.get('photos',[]))),updated_lines=len(train))
    (dest/'train.json').write_text(json.dumps(meta))
    print(json.dumps(dict(before=before,after=after,accepted=accepted,hard_lines=len(hard),
                          replay_lines=len(replay),eligible_epoch=best is not None)))


if __name__=='__main__':
    main(*map(Path,sys.argv[1:]))
