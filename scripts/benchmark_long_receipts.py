import os,json,time,statistics,hashlib
from pathlib import Path
import cv2,numpy as np,onnxruntime as ort
R=Path(__file__).resolve().parent.parent; T=Path(os.environ['TEMP'])/'grid_long_tune'; T.mkdir(exist_ok=True)
inv=json.loads((R/'data/dataset_inventory.json').read_text(encoding='utf8'))['images']
indices=[0,1,2,3,4,5,6,8,10,12,13,15,16,18,21,39,28,31,32,38,33,43,45,37]
so=ort.SessionOptions();so.intra_op_num_threads=4;so.log_severity_level=3
session=ort.InferenceSession(str(R/'models/picodet_layout_1x_table.onnx'),so,providers=['CPUExecutionProvider'])
mean=np.array([.485,.456,.406],np.float32);std=np.array([.229,.224,.225],np.float32)
def predict(im,threshold):
 h,w=im.shape[:2]; rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB); a=(cv2.resize(rgb,(608,800),interpolation=cv2.INTER_CUBIC).astype(np.float32)/255-mean)/std
 pred,count=session.run(None,{'image':np.ascontiguousarray(a.transpose(2,0,1)[None]),'scale_factor':np.array([[800/h,608/w]],np.float32)})
 return [{'score':float(x[1]),'xyxy':[float(v) for v in x[2:6]]} for x in pred[:int(count[0])] if int(x[0])==0 and x[1]>=threshold]
def run(im,mode):
 h,w=im.shape[:2]; start=time.perf_counter(); boxes=[]
 if mode=='baseline': boxes=predict(im,.5)
 if mode=='lower_threshold': boxes=predict(im,.2)
 if mode=='fallback':
  boxes=predict(im,.5)
  if not boxes:
   fragments=[]
   for starty,endy in [(0,int(h*.6)),(int(h*.2),int(h*.8)),(int(h*.4),h)]:
    chunk=predict(im[starty:endy],.5)
    for box in chunk:
     box['xyxy'][1]+=starty; box['xyxy'][3]+=starty; fragments.append(box)
   if len(fragments)==3:
    coords=np.array([b['xyxy'] for b in fragments]); left=max(coords[:,0]);right=min(coords[:,2]); ordered=coords[np.argsort(coords[:,1])]; connected=all(ordered[j,3]>=ordered[j+1,1] for j in range(2))
    if right>left and connected:
     boxes=[{'score':min(b['score'] for b in fragments),'xyxy':[float(coords[:,0].min()),float(coords[:,1].min()),float(coords[:,2].max()),float(coords[:,3].max())],'note':'merged three tiles'}]
 if mode=='tiles':
  for starty,endy in [(0,int(h*.6)),(int(h*.2),int(h*.8)),(int(h*.4),h)]:
   for box in predict(im[starty:endy],.5):
    box['xyxy'][1]+=starty;box['xyxy'][3]+=starty;box['tile']=[starty,endy];boxes.append(box)
 return boxes,(time.perf_counter()-start)*1000
out=[]
for idx in indices:
 im=cv2.imdecode(np.fromfile(str(R/inv[idx]['path']),np.uint8),1); row={'index':idx,'path':inv[idx]['path'],'sha256':inv[idx]['sha256'],'models':{}}
 for mode in ['baseline','lower_threshold','tiles','fallback']:
  run(im,mode); times=[]
  for _ in range(3): boxes,ms=run(im,mode);times.append(ms)
  row['models'][mode]={'boxes':boxes,'ms':statistics.median(times),'times_ms':times};vis=im.copy()
  for box in boxes:
   p=np.rint(box['xyxy']).astype(int); cv2.rectangle(vis,tuple(p[:2]),tuple(p[2:]),(0,0,255),max(3,im.shape[1]//250))
  cv2.imencode('.jpg',vis,[cv2.IMWRITE_JPEG_QUALITY,85])[1].tofile(str(T/f'{idx}_{mode}.jpg'))
 out.append(row); print(idx,[(m,len(row['models'][m]['boxes']),round(row['models'][m]['ms'])) for m in row['models']],flush=True)
(R/'reports/эксперимент_длинные_чеки_данные.json').write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')

