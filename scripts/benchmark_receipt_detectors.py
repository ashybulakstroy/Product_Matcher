"""Benchmark candidate receipt-region models on the same images, CPU only."""
import os,sys,json,time,statistics,hashlib,traceback
from pathlib import Path
import cv2,numpy as np,torch,segmentation_models_pytorch as smp
from flattener import runtime
from flattener.regions.context import load_onnx_segmenter,ContextSegmenterConfig,gate_page_region
ROOT=Path(__file__).resolve().parent.parent;TEMP=Path(os.environ['TEMP'])/'receipt_candidates_v2';TEMP.mkdir(exist_ok=True)
sys.path.insert(0,str(ROOT/'scripts/vendor_document_scanner'))
from Structure.model.Detector import GetModel
from Structure.getConfig import config_
INV=json.loads((ROOT/'data/dataset_inventory.json').read_text(encoding='utf8'))['images']
IDX=[0,1,2,3,4,5,6,8,10,12,13,15,16,18,21,39,28,31,32,38,43,45,37]
cv2.setNumThreads(4);torch.set_num_threads(4);runtime.set_threads(4)
def loading(fn):
 t=time.perf_counter();m=fn();return m,(time.perf_counter()-t)*1000
def load_scanner():
 m=GetModel(config_);m.load_state_dict(torch.load(ROOT/'models/receipt_detectors/Scanner-Detector.pth',map_location='cpu',weights_only=True));return m.eval()
def load_fairscan():
 m=smp.DeepLabV3Plus(encoder_name='mobilenet_v2',encoder_weights=None,in_channels=3,classes=1);m.load_state_dict(torch.load(ROOT/'models/receipt_detectors/fairscan.pt',map_location='cpu',weights_only=True));return m.eval()
def load_gate():return load_onnx_segmenter(ROOT/'models/flattener/gate.onnx',ContextSegmenterConfig())
models={};loads={}
for name,fn in [('Scanner_UNet',load_scanner),('FairScan',load_fairscan),('Flattener_gate',load_gate)]:models[name],loads[name]=loading(fn);print('loaded',name,round(loads[name]),flush=True)
def segment_box(mask,w,h):
 cs,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
 if not cs:return None
 c=max(cs,key=cv2.contourArea);x,y,bw,bh=cv2.boundingRect(c);mh,mw=mask.shape
 return [int(x*w/mw),int(y*h/mh),min(w,int((x+bw)*w/mw)),min(h,int((y+bh)*h/mh))]
def run(name,im):
 h,w=im.shape[:2]; start=time.perf_counter();pre=infer=post=None;err=None;mask=None;box=None
 try:
  if name=='Scanner_UNet':
   gray=cv2.cvtColor(im,cv2.COLOR_RGB2GRAY);small=cv2.resize(gray,(256,256),interpolation=cv2.INTER_AREA);x=torch.tensor(small,dtype=torch.float32);std=x.std()
   if std<1e-6:raise ValueError('constant image: normalization undefined')
   x=((x-x.mean())/std)[None,None];pre=(time.perf_counter()-start)*1000;t=time.perf_counter()
   with torch.inference_mode():p=torch.sigmoid(models[name](x)).numpy()[0,0]
   infer=(time.perf_counter()-t)*1000;t=time.perf_counter();mask=np.uint8(p>p.mean()+abs(p.std()/2))*255;box=segment_box(mask,w,h)
  elif name=='FairScan':
   rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB);a=cv2.resize(rgb,(256,256),interpolation=cv2.INTER_LINEAR).astype(np.float32)/255;a=(a-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32);x=torch.from_numpy(np.ascontiguousarray(a.transpose(2,0,1)[None]));pre=(time.perf_counter()-start)*1000;t=time.perf_counter()
   with torch.inference_mode():p=torch.sigmoid(models[name](x)).numpy()[0,0]
   infer=(time.perf_counter()-t)*1000;t=time.perf_counter();mask=np.uint8(p>=.5)*255;box=segment_box(mask,w,h)
  else:
   rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB);pre=(time.perf_counter()-start)*1000;t=time.perf_counter();p=models[name].predict_probability(rgb);infer=(time.perf_counter()-t)*1000;t=time.perf_counter()
   try:
    gate=gate_page_region(p,(h,w));b=gate.region;box=[round(b.left),round(b.top),round(b.right),round(b.bottom)];mask=np.uint8(gate.estimate.mask)*255
   except Exception as e:err='gate_rejected: '+str(e)
  post=(time.perf_counter()-t)*1000
 except Exception as e:err=type(e).__name__+': '+str(e)
 return {'box':box,'error':err,'pre_ms':pre,'infer_ms':infer,'post_ms':post,'total_ms':(time.perf_counter()-start)*1000,'mask':mask}
result={'models':list(models),'load_ms':loads,'threads':4,'indices':IDX,'images':[]}
for idx in IDX:
 x=INV[idx];im=cv2.imdecode(np.fromfile(str(ROOT/x['path']),np.uint8),1);row={'index':idx,'sha256':x['sha256'],'path':x['path'],'size':list(im.shape[1::-1]),'models':{}}
 for name in models:
  run(name,im);runs=[run(name,im) for _ in range(3)];r=sorted(runs,key=lambda z:z['total_ms'])[1];mask=r.pop('mask');r['repeats_ms']=[z['total_ms'] for z in runs];vis=im.copy()
  if mask is not None:
   mm=cv2.resize(mask,(im.shape[1],im.shape[0]),interpolation=cv2.INTER_NEAREST)>0;vis[mm]=(vis[mm].astype(np.float32)*.72+np.array([0,190,0],np.float32)*.28).astype(np.uint8)
  if r['box'] is not None:
   p=r['box'];cv2.rectangle(vis,tuple(p[:2]),tuple(p[2:]),(0,0,255),max(3,im.shape[1]//300))
  cv2.imencode('.jpg',vis,[cv2.IMWRITE_JPEG_QUALITY,83])[1].tofile(str(TEMP/f'{idx}_{name}.jpg'));row['models'][name]=r
  print(idx,name,'box' if r['box'] else 'none',round(r['total_ms']),str(r['error'] or '')[:50],flush=True)
 result['images'].append(row);(ROOT/'reports/сравнение_детекторов_бумаги_данные.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')

