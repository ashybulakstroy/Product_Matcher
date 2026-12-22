"""Experimental padded table ROI; source model is unchanged."""
import os,json,time,statistics,math
from pathlib import Path
import cv2,numpy as np,onnxruntime as ort
R=Path(__file__).resolve().parent.parent; T=Path(os.environ['TEMP'])/'grid_roi_padding';T.mkdir(exist_ok=True)
items=json.loads((R/'data/dataset_inventory.json').read_text(encoding='utf8'))['images']
opt=ort.SessionOptions();opt.intra_op_num_threads=4;opt.log_severity_level=3
session=ort.InferenceSession(str(R/'models/picodet_layout_1x_table.onnx'),opt,providers=['CPUExecutionProvider'])
mean=np.array([.485,.456,.406],np.float32);std=np.array([.229,.224,.225],np.float32)
def predict(im):
 h,w=im.shape[:2];rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB);a=(cv2.resize(rgb,(608,800),interpolation=cv2.INTER_CUBIC).astype(np.float32)/255-mean)/std
 pred,count=session.run(None,{'image':np.ascontiguousarray(a.transpose(2,0,1)[None]),'scale_factor':np.array([[800/h,608/w]],np.float32)})
 return [{'score':float(x[1]),'xyxy':[float(v) for v in x[2:6]]} for x in pred[:int(count[0])] if int(x[0])==0 and x[1]>=.5]
def process(im):
 h,w=im.shape[:2];start=time.perf_counter(); boxes=predict(im); source='full'; review=[]
 if not boxes:
  source='tiles'; fragments=[]
  for sy,ey in [(0,int(.6*h)),(int(.2*h),int(.8*h)),(int(.4*h),h)]:
   for b in predict(im[sy:ey]):
    b['xyxy'][1]+=sy;b['xyxy'][3]+=sy;fragments.append(b)
  if len(fragments)==3:
   c=np.array([b['xyxy'] for b in fragments]);o=c[np.argsort(c[:,1])]
   if max(c[:,0])<min(c[:,2]) and all(o[i,3]>=o[i+1,1] for i in range(2)):
    boxes=[{'score':min(b['score'] for b in fragments),'xyxy':[float(c[:,0].min()),float(c[:,1].min()),float(c[:,2].max()),float(c[:,3].max())]}]
  if not boxes:review.append('no reliable detection')
 if len(boxes)>1:review.append('multiple detections')
 out=[]
 for b in boxes:
  x1,y1,x2,y2=b['xyxy'];dx=max(16,(x2-x1)*.10);dy=max(16,(y2-y1)*.05)
  roi=[max(0,math.floor(x1-dx)),max(0,math.floor(y1-dy)),min(w,math.ceil(x2+dx)),min(h,math.ceil(y2+dy))]
  clipped=roi[0]==0 or roi[1]==0 or roi[2]==w or roi[3]==h
  if clipped:review.append('padding touches image boundary')
  out.append({'raw':b,'roi':roi})
 return {'boxes':out,'source':source,'review':review,'ms':(time.perf_counter()-start)*1000}
results=[]
for i in range(54):
 im=cv2.imdecode(np.fromfile(str(R/items[i]['path']),np.uint8),1)
 if im is None:continue
 process(im);times=[]
 for _ in range(3):r=process(im);times.append(r['ms'])
 r['ms']=statistics.median(times);r['times_ms']=times;r.update(index=i,sha256=items[i]['sha256'],path=items[i]['path'],size=[im.shape[1],im.shape[0]])
 vis=im.copy()
 for b in r['boxes']:
  a=np.rint(b['raw']['xyxy']).astype(int);cv2.rectangle(vis,tuple(a[:2]),tuple(a[2:]),(0,0,255),max(2,im.shape[1]//350));p=b['roi'];cv2.rectangle(vis,tuple(p[:2]),tuple(p[2:]),(0,180,0),max(3,im.shape[1]//300))
 cv2.imencode('.jpg',vis,[cv2.IMWRITE_JPEG_QUALITY,85])[1].tofile(str(T/f'{i}.jpg'))
 results.append(r);print(i,r['source'],len(r['boxes']),r['review'],round(r['ms']),flush=True)
(R/'reports/проверка_запаса_roi_данные.json').write_text(json.dumps(results,ensure_ascii=False,indent=2),encoding='utf8')
