"""Experimental receipt candidate validation with per-stage timings.
Does not certify paper boundaries or authorize cropping; ambiguous results require review.
"""
from pathlib import Path
import argparse,json,time,math
import cv2,numpy as np,onnxruntime as ort
ROOT=Path(__file__).resolve().parent.parent.parent
MEAN=np.array([.485,.456,.406],np.float32);STD=np.array([.229,.224,.225],np.float32)
def clock():return time.perf_counter_ns()/1e6

def iou(a,b):
 x1=max(a[0],b[0]);y1=max(a[1],b[1]);x2=min(a[2],b[2]);y2=min(a[3],b[3]);inter=max(0,x2-x1)*max(0,y2-y1);return inter/max(1,(a[2]-a[0])*(a[3]-a[1])+(b[2]-b[0])*(b[3]-b[1])-inter)

def candidates(gray):
 h,w=gray.shape; choices=[]
 for thresh in (0,120,160,200):
  _,mask=cv2.threshold(gray,thresh,255,cv2.THRESH_BINARY+(cv2.THRESH_OTSU if thresh==0 else 0));mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
  contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE);group=[]
  for c in contours:
   area=cv2.contourArea(c);rect=cv2.minAreaRect(c);(cx,cy),(a,b),_=rect
   if min(a,b)<10 or not h*w*.025<area<h*w*.9:continue
   fill=area/(a*b);ratio=max(a,b)/min(a,b)
   if fill<.65 or ratio<1.3:continue
   center=1-min(1,abs(cx-w/2)/(w/2)*.3+abs(cy-h/2)/(h/2)*.3)
   p=cv2.boxPoints(rect);x,y,bw,bh=cv2.boundingRect(p.astype(np.float32));group.append({'score':area*fill*center,'poly':p,'box':[x,y,x+bw,y+bh],'ratio':ratio,'threshold':thresh})
  choices.extend(group)
 return sorted(choices,key=lambda z:z['score'],reverse=True)

class ReceiptValidator:
 def __init__(self,model_path=None,threads=4,*,allow_spinning=True):
  opt=ort.SessionOptions();opt.intra_op_num_threads=threads;opt.log_severity_level=3
  if not allow_spinning:
   opt.add_session_config_entry('session.intra_op.allow_spinning','0')
   opt.add_session_config_entry('session.inter_op.allow_spinning','0')
  self.session=ort.InferenceSession(str(model_path or ROOT/'models/picodet_layout_1x_table.onnx'),opt,providers=['CPUExecutionProvider'])
 def table(self,im):
  h,w=im.shape[:2];rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB);a=(cv2.resize(rgb,(608,800),interpolation=cv2.INTER_CUBIC).astype(np.float32)/255-MEAN)/STD
  pred,count=self.session.run(None,{'image':np.ascontiguousarray(a.transpose(2,0,1)[None]),'scale_factor':np.array([[800/h,608/w]],np.float32)})
  return [{'score':float(v[1]),'xyxy':[float(x) for x in v[2:6]]} for v in pred[:int(count[0])] if int(v[0])==0 and v[1]>=.5]
 def run(self,im):
  begin=clock();stages={};signals={};reasons=[];h,w=im.shape[:2]
  t=clock();smallscale=600/max(h,w);small=cv2.resize(im,(round(w*smallscale),round(h*smallscale)));gray=cv2.GaussianBlur(cv2.cvtColor(small,cv2.COLOR_BGR2GRAY),(5,5),0);cs=candidates(gray);stages['fast_receipt_search_ms']=clock()-t
  t=clock();tables=self.table(im);stages['picodet_table_ms']=clock()-t
  if not cs:
   stages.update(edge_transition_ms=None,continuation_ms=None,frame_boundary_ms=None,table_consistency_ms=None,threshold_stability_ms=None,decision_ms=None)
   return {'status':'not_found','reasons':['receipt_candidate_not_found'],'table_boxes':tables,'candidate':None,'signals':signals,'timings_ms':{**stages,'total_ms':clock()-begin},'long_receipt':'unknown'}
  c=cs[0];poly=c['poly'];sw=gray.shape[1];sh=gray.shape[0]
  t=clock();x1,y1,x2,y2=c['box'];boundary=(x1<=2 or y1<=2 or x2>=sw-2 or y2>=sh-2);signals['candidate_touches_frame']=boundary
  if boundary:reasons.append('candidate_touches_frame')
  stages['frame_boundary_ms']=clock()-t
  t=clock();inside=np.zeros_like(gray);cv2.fillConvexPoly(inside,np.rint(poly).astype(np.int32),255);kernel=np.ones((9,9),np.uint8);inner=cv2.erode(inside,kernel);outer=cv2.dilate(inside,kernel);ring_in=(inside>0)&(inner==0);ring_out=(outer>0)&(inside==0)
  delta=abs(float(np.median(gray[ring_in]))-float(np.median(gray[ring_out]))) if np.any(ring_in) and np.any(ring_out) else 0.;signals['boundary_median_contrast']=delta
  if delta<10:reasons.append('weak_paper_background_transition')
  stages['edge_transition_ms']=clock()-t
  t=clock();extended=False
  for k in range(4):
   p=poly[k];q=poly[(k+1)%4];mid=(p+q)/2;center=poly.mean(axis=0);direction=mid-center;length=float(np.linalg.norm(direction))
   if length<1:continue
   direction/=length;pp=mid+direction*8;ii=mid-direction*8;px,py=np.rint(pp).astype(int);ix,iy=np.rint(ii).astype(int)
   if 1<=px<sw-1 and 1<=py<sh-1 and 1<=ix<sw-1 and 1<=iy<sh-1 and abs(float(gray[py,px])-float(gray[iy,ix]))<8:extended=True
  signals['possible_paper_continuation']=extended
  if extended:reasons.append('possible_paper_continuation')
  stages['continuation_ms']=clock()-t
  t=clock();alternatives={}
  for z in cs:
   if z['threshold']!=c['threshold']:alternatives[z['threshold']]=max(alternatives.get(z['threshold'],0),iou(c['box'],z['box']))
  agreements=sum(v>=.8 for v in alternatives.values());signals['stable_other_thresholds']=agreements;signals['threshold_agreement_ious']=alternatives
  if agreements<2:reasons.append('thresholds_disagree')
  stages['threshold_stability_ms']=clock()-t
  t=clock();table_consistent=None
  if len(tables)==1:
   x1,y1,x2,y2=tables[0]['xyxy'];pts=np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]],np.float32)*smallscale
   table_consistent=all(cv2.pointPolygonTest(poly,tuple(map(float,p)),False)>=0 for p in pts)
   if not table_consistent:reasons.append('table_outside_receipt_candidate')
  else:reasons.append('table_missing_or_ambiguous')
  signals['table_fits_candidate']=table_consistent;stages['table_consistency_ms']=clock()-t
  t=clock();status='candidate_passed_checks' if not reasons else 'uncertain';stages['decision_ms']=clock()-t
  return {'status':status,'reasons':reasons,'candidate':{'polygon':(poly/smallscale).tolist(),'aspect_ratio':float(c['ratio']),'threshold':c['threshold']},'table_boxes':tables,'signals':signals,'timings_ms':{**stages,'total_ms':clock()-begin},'long_receipt':'unknown'}

def main():
 ap=argparse.ArgumentParser();ap.add_argument('image');a=ap.parse_args();im=cv2.imdecode(np.fromfile(a.image,np.uint8),1)
 if im is None:raise SystemExit('Cannot read image')
 print(json.dumps(ReceiptValidator().run(im),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
