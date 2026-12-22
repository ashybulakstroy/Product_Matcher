"""Exploratory document contour detection; candidate only, not a reliable classifier."""
import json,os,time,statistics,base64
from pathlib import Path
import cv2,numpy as np
R=Path(__file__).resolve().parent.parent; T=Path(os.environ['TEMP'])/'grid_receipt_roi';T.mkdir(exist_ok=True)
items=json.loads((R/'data/dataset_inventory.json').read_text(encoding='utf8'))['images']
def find(im):
 t=time.perf_counter();h,w=im.shape[:2];scale=600/max(h,w);small=cv2.resize(im,(round(w*scale),round(h*scale)));gray=cv2.cvtColor(small,cv2.COLOR_BGR2GRAY);gray=cv2.GaussianBlur(gray,(5,5),0); candidates=[]
 for thr in [0,120,160,200]:
  mode=cv2.THRESH_BINARY+(cv2.THRESH_OTSU if thr==0 else 0);_,mask=cv2.threshold(gray,thr,255,mode);mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8));contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
  for c in contours:
   area=cv2.contourArea(c);rect=cv2.minAreaRect(c);(cx,cy),(a,b),_=rect
   if min(a,b)<10 or area<small.shape[0]*small.shape[1]*.025 or area>small.shape[0]*small.shape[1]*.9:continue
   fill=area/(a*b); ratio=max(a,b)/min(a,b)
   if fill<.65 or ratio<1.3:continue
   center=1-min(1,abs(cx-small.shape[1]/2)/(small.shape[1]/2)*.3+abs(cy-small.shape[0]/2)/(small.shape[0]/2)*.3)
   score=area*fill*center; candidates.append((score,rect,ratio,fill))
 if not candidates:return {'rect':None,'ratio':None,'ms':(time.perf_counter()-t)*1000}
 _,rect,ratio,fill=max(candidates,key=lambda x:x[0]);p=cv2.boxPoints(rect)/scale
 return {'rect':p.tolist(),'ratio':ratio,'fill':fill,'ms':(time.perf_counter()-t)*1000}
rows=[]
for i in range(54):
 im=cv2.imdecode(np.fromfile(str(R/items[i]['path']),np.uint8),1);find(im);ts=[]
 for _ in range(3):r=find(im);ts.append(r['ms'])
 r['ms']=statistics.median(ts);r.update(index=i,path=items[i]['path']);vis=im.copy()
 if r['rect'] is not None:
  p=np.rint(r['rect']).astype(np.int32);cv2.polylines(vis,[p],True,(0,180,0),max(3,im.shape[1]//300))
 cv2.imencode('.jpg',vis,[cv2.IMWRITE_JPEG_QUALITY,85])[1].tofile(str(T/f'{i}.jpg'));rows.append(r);print(i,round(r['ratio'],2) if r['ratio'] else None,round(r['ms'],1),flush=True)
(R/'reports/эксперимент_roi_чека_данные.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2),encoding='utf8')
