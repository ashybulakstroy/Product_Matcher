"""Experimental FairScan -> PicoDet -> conditional Flattener cascade.
Returned 'candidate' is NOT calibrated and must not be treated as a production confidence.
"""
import argparse,json,time,math
from pathlib import Path
import numpy as np,cv2,torch,segmentation_models_pytorch as smp
from flattener import runtime
from flattener.regions.context import load_onnx_segmenter,ContextSegmenterConfig,gate_page_region
import sys as _sys
_sys.path[:0]=[str(Path(__file__).resolve().parent.parent/'App'/'grid')]
from receipt_roi_validator import ReceiptValidator
ROOT=Path(__file__).resolve().parent.parent

def timer():return time.perf_counter_ns()/1e6

def biggest(mask,w,h):
 cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
 if not cs:return None
 c=max(cs,key=cv2.contourArea);x,y,bw,bh=cv2.boundingRect(c);mh,mw=mask.shape
 return [int(x*w/mw),int(y*h/mh),min(w,math.ceil((x+bw)*w/mw)),min(h,math.ceil((y+bh)*h/mh))]

def pad(box,w,h,policy='baseline'):
 x1,y1,x2,y2=box
 if policy=='small_padding':dx=max(8,(x2-x1)*.05);dy=max(8,(y2-y1)*.025)
 else:dx=max(16,(x2-x1)*.1);dy=max(16,(y2-y1)*.05)
 return [max(0,math.floor(x1-dx)),max(0,math.floor(y1-dy)),min(w,math.ceil(x2+dx)),min(h,math.ceil(y2+dy))]

def overlap_check(paper,table,w,h,policy='baseline'):
 """Conservative edge/containment heuristic; not proof of completeness."""
 errors=[]
 if paper is None:errors.append('paper_not_detected');return errors
 if len(table)!=1:errors.append('table_missing_or_multiple');return errors
 raw=table[0]['xyxy'];roi=pad(raw,w,h,policy)
 if any([roi[0]<=0,roi[1]<=0,roi[2]>=w,roi[3]>=h]):errors.append('table_padding_hits_image_edge')
 # Original-source policy preserves paper-external padding; raw detected table still must fit paper.
 compare=[max(0,raw[0]),max(0,raw[1]),min(w,raw[2]),min(h,raw[3])] if policy=='original_full_padding' else roi
 if compare[0]<paper[0] or compare[1]<paper[1] or compare[2]>paper[2] or compare[3]>paper[3]:errors.append('table_outside_paper_roi' if policy=='original_full_padding' else 'table_padding_outside_paper_roi')
 return errors

class Cascade:
 def __init__(self,policy='baseline'):
  if policy not in ('baseline','small_padding','original_full_padding'):raise ValueError('unsupported policy')
  self.policy=policy
  cv2.setNumThreads(4);torch.set_num_threads(4);runtime.set_threads(4);t=timer()
  self.fair=smp.DeepLabV3Plus(encoder_name='mobilenet_v2',encoder_weights=None,in_channels=3,classes=1)
  self.fair.load_state_dict(torch.load(ROOT/'models/receipt_detectors/fairscan.pt',map_location='cpu',weights_only=True));self.fair.eval();self.load_fair_ms=timer()-t;t=timer()
  self.gate=load_onnx_segmenter(ROOT/'models/flattener/gate.onnx',ContextSegmenterConfig());self.load_gate_ms=timer()-t;t=timer();self.det=ReceiptValidator();self.load_pico_ms=timer()-t
 def fairscan(self,im):
  h,w=im.shape[:2];rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB);a=cv2.resize(rgb,(256,256),interpolation=cv2.INTER_LINEAR).astype(np.float32)/255
  a=(a-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
  with torch.inference_mode():p=torch.sigmoid(self.fair(torch.from_numpy(np.ascontiguousarray(a.transpose(2,0,1)[None])))).numpy()[0,0]
  mask=(p>=.5).astype(np.uint8)*255;return biggest(mask,w,h),mask
 def flattener(self,im):
  h,w=im.shape[:2];p=self.gate.predict_probability(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
  try:
   x=gate_page_region(p,(h,w));r=x.region;return [round(r.left),round(r.top),round(r.right),round(r.bottom)],None,bool(x.touched_borders)
  except Exception as e:return None,str(e),None
 def tile(self,im):
  h,w=im.shape[:2];fragments=[];timings=[]
  for sy,ey in [(0,int(h*.6)),(int(h*.2),int(h*.8)),(int(h*.4),h)]:
   t=timer();parts=self.det.table(im[sy:ey]);timings.append(timer()-t)
   for part in parts:
    part['xyxy'][1]+=sy;part['xyxy'][3]+=sy;fragments.append(part)
  if len(fragments)!=3:return None,timings
  c=np.array([p['xyxy'] for p in fragments]);ordered=c[np.argsort(c[:,1])]
  if not (max(c[:,0])<min(c[:,2]) and all(ordered[i,3]>=ordered[i+1,1] for i in range(2))):return None,timings
  return {'score':min(x['score'] for x in fragments),'xyxy':[float(c[:,0].min()),float(c[:,1].min()),float(c[:,2].max()),float(c[:,3].max())]},timings
 def process(self,im):
  start=timer();h,w=im.shape[:2];times={};t=timer();paper,mask=self.fairscan(im);times['fairscan_ms']=timer()-t
  t=timer();tables=self.det.table(im);times['picodet_ms']=timer()-t
  t=timer();reasons=overlap_check(paper,tables,w,h,self.policy);ratio=max((paper[2]-paper[0]),(paper[3]-paper[1]))/max(1,min((paper[2]-paper[0]),(paper[3]-paper[1]))) if paper else None
  # Exploratory trigger only, not a calibrated definition of long receipts.
  long=ratio is not None and ratio>=3.0
  if paper is not None and mask.mean()>240:reasons.append('fairscan_mask_covers_almost_all')
  if long:reasons.append('long_aspect_ratio_unvalidated')
  times['fast_validation_ms']=timer()-t;initial=list(reasons);route='FairScan';gate_error=None;frame_touches=None
  if reasons:
   t=timer();paper,gate_error,frame_touches=self.flattener(im);times['flattener_ms']=timer()-t;route='Flattener';t=timer();reasons=overlap_check(paper,tables,w,h,self.policy)
   if gate_error:reasons.append('flattener_rejected')
   times['fallback_validation_ms']=timer()-t
  tile_times=[];tile_box=None
  horizontal=bool(paper and paper[2]-paper[0]>paper[3]-paper[1])
  if (long or not tables) and horizontal:
   reasons.append('horizontal_tiling_not_supported')
  if (long or not tables) and not horizontal:
   t=timer();tile_box,tile_times=self.tile(im);times['tiles_total_ms']=timer()-t
   if tile_box:
    if not tables:tables=[tile_box]
    elif len(tables)==1:
     b=tables[0]['xyxy'];q=tile_box['xyxy'];tables=[{'score':min(tables[0]['score'],tile_box['score']),'xyxy':[min(b[0],q[0]),min(b[1],q[1]),max(b[2],q[2]),max(b[3],q[3])]}]
   else:reasons.append('tiles_do_not_agree')
   t=timer();reasons=list(dict.fromkeys(reasons+overlap_check(paper,tables,w,h,self.policy)))
   if tile_box and tables and len(tables)==1:reasons=[r for r in reasons if r!='table_missing_or_multiple']
   times['final_validation_ms']=timer()-t
  table_roi=pad(tables[0]['xyxy'],w,h,self.policy) if len(tables)==1 else None
  fair_edge=bool(mask[0,:].any() or mask[-1,:].any() or mask[:,0].any() or mask[:,-1].any())
  paper_edge=frame_touches if route=='Flattener' else fair_edge
  return {'padding_policy':self.policy,'paper_touches_image_edge':paper_edge,'fair_mask_touches_image_edge':fair_edge,'status':'candidate_passed_checks' if not reasons else 'not_confident','experimental':True,'route':route,'paper_roi':paper,'table_roi':table_roi,'table_boxes':tables,'fair_paper_roi':biggest(mask,w,h),'fair_ratio':ratio,'long_triggered':long,'initial_reasons':initial,'reasons':reasons,'flattener_error':gate_error,'tile_ms':tile_times,'timings_ms':{**times,'total_ms':timer()-start}}

def main():
 p=argparse.ArgumentParser();p.add_argument('image');p.add_argument('--policy',choices=('baseline','small_padding','original_full_padding'),default='baseline');a=p.parse_args();im=cv2.imdecode(np.fromfile(a.image,np.uint8),1)
 if im is None:raise SystemExit('Could not read image')
 print(json.dumps(Cascade(policy=a.policy).process(im),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
