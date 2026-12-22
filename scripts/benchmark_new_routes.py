import sys,os,json,time,importlib
from pathlib import Path
T=Path(os.environ['TEMP'])
sys.path.insert(0,str(T/'fld38'))
os.environ['YOLO_CONFIG_DIR']=str(T)
from batch_receipt_grid import cv2,np,read_image,model,FairScanPaper,LongReceiptFallback
from fast_receipt_grid import FastDetector,solve_routed
ROOT=Path(__file__).resolve().parents[1]
class Yolo:
 size=640
 def __init__(self):
  import torch,ultralytics
  self.torch=torch
  f=T/'yolo26n-tablebank.pt'
  allowed=[np.dtypes.Float64DType,np.dtypes.Float32DType]
  for key in torch.serialization.get_unsafe_globals_in_checkpoint(f):
   assert key.startswith(('ultralytics.nn.','torch.nn.modules.','ultralytics.utils.')) or key in ('numpy.dtype','numpy._core.multiarray.scalar')
   module,name=key.rsplit('.',1)
   allowed.append(getattr(importlib.import_module(module),name))
  with torch.serialization.safe_globals(allowed):
   ck=torch.load(f,map_location='cpu',weights_only=True)
  self.net=(ck.get('ema') or ck['model']).float().eval()
  print(self.net.names,flush=True)
 def infer(self,img):
  with self.torch.inference_mode():
   return self.net(self.torch.from_numpy(img).float()[None]/255)[0][0].numpy()
 def table(self,im):
  h,w=im.shape[:2];s=self.size/max(h,w);u,v=round(w*s),round(h*s)
  x,y=(self.size-u)//2,(self.size-v)//2
  img=np.full((self.size,self.size,3),114,np.uint8)
  img[y:y+v,x:x+u]=cv2.resize(im,(u,v))
  z=self.infer(img[:,:,::-1].transpose(2,0,1).copy())
  if z.shape[0]==5:
   z=z.T
   z=z[z[:,4]>=.35].copy()
   z[:,:2]-=z[:,2:4]/2
   keep=cv2.dnn.NMSBoxes(z[:,:4].tolist(),z[:,4].tolist(),.35,.45)
   z=z[np.asarray(keep,dtype=int).reshape(-1)]
   z[:,2:4]+=z[:,:2]
  return [dict(xyxy=np.clip((r[:4]-[x,y,x,y])/s,0,[w,h,w,h]).tolist(),score=float(r[4])) for r in z if r[4]>=.35]

class YoloOnnx(Yolo):
 def __init__(self):
  import onnxruntime as ort
  opts=ort.SessionOptions()
  opts.intra_op_num_threads=4
  opts.inter_op_num_threads=1
  opts.add_session_config_entry('session.intra_op.allow_spinning','0')
  self.session=ort.InferenceSession(str(ROOT/'models/yolo26n-tablebank.onnx'),opts,providers=['CPUExecutionProvider'])
 def infer(self,img):
  return self.session.run(None,{'image':img.astype(np.float32)[None]/255})[0][0]

class Lines:
 def __init__(self,k):
  self.k=k
  if k=='fld':self.fld=cv2.ximgproc.createFastLineDetector(25)
 def table(self,im):
  h,w=im.shape[:2];s=min(1,900/max(h,w))
  g=cv2.resize(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),None,fx=s,fy=s,interpolation=cv2.INTER_AREA)
  H,W=g.shape
  if self.k=='fld':
   ls=self.fld.detect(g)
   if ls is None:return []
   lines=[(min(x,u),(y+v)/2,max(x,u)) for x,y,u,v in ls.reshape(-1,4) if abs(y-v)<.14*abs(x-u) and abs(x-u)>.23*W]
  else:
   a=cv2.adaptiveThreshold(g,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,15,8)
   if self.k=='rlsa':
    # Closing along each scanline fills short white runs between foreground pixels.
    a=cv2.morphologyEx(cv2.dilate(a,np.ones((3,1),np.uint8)),cv2.MORPH_CLOSE,np.ones((1,7),np.uint8))
    lines=[(x,y,x+u) for x,y,u,v in cv2.connectedComponentsWithStats(cv2.morphologyEx(a,cv2.MORPH_OPEN,np.ones((1,38),np.uint8)))[2][1:,:4] if u>W*.32 and v<.12*u]
   else:
    a=cv2.dilate(a,np.ones((5,1),np.uint8))
    proj=(a>0).sum(1)
    ys=np.flatnonzero(proj>max(W*.30,proj.max()*.65))
    lines=[]
    for group in np.split(ys,np.flatnonzero(np.diff(ys)>1)+1):
     if len(group):
      y=group[proj[group].argmax()];xs=np.flatnonzero(a[y]);lines.append((xs[0],y,xs[-1]))
  if len(lines)<3:return []
  q=np.array(lines,float)
  # Group parallel segments with matching left and right endpoints.
  cluster=max((q[(abs(q[:,0]-l)<W*.09)&(abs(q[:,2]-r)<W*.09)] for l,_,r in q),key=len)
  l,_,r=np.median(cluster,axis=0);ys=np.sort(cluster[:,1])
  if (np.diff(ys)>6).sum()<2 or r-l<W*.34 or ys[-1]-ys[0]<.16*(r-l):return []
  return [dict(xyxy=(np.array([l,ys[0],r,ys[-1]])/s).tolist(),score=1.)]

def main():
 full=sys.argv[1]=='full'
 ref=[json.loads(l) for l in (T/'grid38_installed85.jsonl').read_text().splitlines()] if full else None
 files=[Path(x['file']) for x in ref] if full else sorted((ROOT/'data/input').glob('WhatsApp*.jpeg'))
 if not full:ref=json.loads((T/'grid38_stock.json').read_text())['data']['fast/cpu'][:4]
 cv2.setNumThreads(4);p=LongReceiptFallback(FairScanPaper());seg=model();cpu=FastDetector(allow_spinning=False)
 for k in sys.argv[2:]:
  d=Yolo() if k=='yolo' else YoloOnnx() if k=='onnx' else Lines(k);rows=[]
  for j in range(1 if full else 2):
   for i,f in enumerate(files):
    t=time.perf_counter();im=read_image(f);a=ref[i]['cpu'] if full else ref[i]
    tables=d.table(im);dt=(time.perf_counter()-t)*1000
    class Cached:
     def table(self,image):return tables if image is im else d.table(image)
    r=solve_routed(im,Cached(),seg,missing_table_fallback=p) if tables else None
    native=bool(r and r['state']=='candidate_supported' and r['total_row']['state']=='boxed_candidate')
    if not native:r=solve_routed(im,cpu,seg,missing_table_fallback=p)
    ms=(time.perf_counter()-t)*1000
    same=(a['state'],a['rows'],a['cols'],a['total']['state'])==(r['state'],r.get('row_count'),r.get('columns'),r['total_row']['state'])
    gap=float(np.linalg.norm(np.array(a['cells'])-r['cells'],axis=-1).max()) if same and a['cells'] else 0
    rows.append([i+1,ms,dt,native,same,gap,r['route']])
  (T/f'new38_{sys.argv[1]}_{k}.json').write_text(json.dumps(rows))
  v=np.array([x[1] for x in rows]).reshape(-1,len(files)).mean(0)
  print(k,np.percentile(v,[0,50,95,100]),sum(x[3] for x in rows),[x[0] for x in rows if not x[4]],max(x[5] for x in rows),flush=True)
if __name__=='__main__':main()

