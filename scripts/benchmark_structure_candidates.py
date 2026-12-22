"""Single-pass screening of structure candidates on detected table crops, CPU only."""
import contextlib,io,json,math,os,sys,time,traceback
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','4')
import cv2,numpy as np,onnxruntime as ort
ROOT=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'App'/'grid')]
from receipt_roi_validator import ReceiptValidator
from rapid_table import ModelType,RapidTable,RapidTableInput
from wired_table_rec.main import WiredTableInput,WiredTableRecognition

TEMP=Path(os.environ['TEMP'])/'grid_structure_screen';OUT=ROOT/'reports/модели_структуры_данные.json'
CASES=[0,2,10,16,17,21,23,32,43,45]
def ms(t):return (time.perf_counter()-t)*1000
def tables_boxes(boxes,xy):
 x0,y0=xy;out=[]
 for b in boxes if boxes is not None else []:
  a=np.asarray(b).flatten()
  if len(a)==4:
   x1,y1,x2,y2=a;pts=np.array([[x1,y1],[x2,y1],[x2,y2],[x1,y2]],float)
  elif len(a)==8:pts=a.reshape(4,2).astype(float)
  else:continue
  pts+=np.array([x0,y0]);out.append(pts.tolist())
 return out
def model_tatr(session,img):
 h,w=img.shape[:2];factor=800/max(h,w);nh=max(1,round(h*factor));nw=max(1,round(w*factor))
 rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB);a=cv2.resize(rgb,(nw,nh),interpolation=cv2.INTER_LINEAR).astype(np.float32)/255
 a=(a-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
 logits,boxes=session.run(None,{'pixel_values':np.ascontiguousarray(a.transpose(2,0,1)[None])})
 logits=logits[0];e=np.exp(logits-logits.max(axis=1,keepdims=True));p=e/e.sum(axis=1,keepdims=True)
 labels=p.argmax(axis=1);conf=p.max(axis=1);items=[]
 for l,c,b in zip(labels,conf,boxes[0]):
  if l not in (1,2) or c<.5:continue
  cx,cy,bw,bh=b;items.append({'class':'column' if l==1 else 'row','score':float(c),'bbox':[float((cx-bw/2)*w),float((cy-bh/2)*h),float((cx+bw/2)*w),float((cy+bh/2)*h)]})
 return items
def main():
 TEMP.mkdir(exist_ok=True);cv2.setNumThreads(4)
 inv=json.loads((ROOT/'data/dataset_inventory.json').read_text(encoding='utf8'))['images'];det=ReceiptValidator(threads=4)
 det.table(np.full((240,180,3),255,np.uint8));images={};rows=[]
 for i in CASES:
  im=cv2.imdecode(np.fromfile(str(ROOT/inv[i]['path']),np.uint8),1);t=time.perf_counter();boxes=det.table(im);detect=ms(t)
  item={'index':i,'sha256':inv[i]['sha256'],'pico_ms':detect,'boxes':boxes,'results':{}};rows.append(item)
  if len(boxes)==1:
   b=boxes[0]['xyxy'];h,w=im.shape[:2];pad=max(26,round(.04*(b[2]-b[0])));roi=[max(0,math.floor(b[0]-pad)),max(0,math.floor(b[1]-pad)),min(w,math.ceil(b[2]+pad)),min(h,math.ceil(b[3]+pad))];item['roi']=roi;images[i]=(im,roi)
 data={'setup':{'cases':CASES,'ocr':False,'python':'3.14','cv2_threads':4,'warmup':'one synthetic image for each engine',
   'timing':'one PicoDet per image; each model one run on same crop; partial_total includes that PicoDet; excludes loading, read and final validation',
   'warning':'no validated reference labels; returned cell/row counts not quality; thread config wired_table_rec default'},'images':rows,'models':{}}
 specs=[('SLANet-plus','rapid',ModelType.SLANETPLUS,'slanet-plus.onnx'),('SLANet-EN','rapid',ModelType.PPSTRUCTURE_EN,'en_ppstructure_mobile_v2_SLANet.onnx'),('SLANet-ZH','rapid',ModelType.PPSTRUCTURE_ZH,'ch_ppstructure_mobile_v2_SLANet.onnx'),('UNet','wired','unet','unet.onnx'),('Cycle-CenterNet','wired','cycle_center_net','cycle_center_net.onnx'),('Table Transformer v1.1 INT8','tatr',None,'table_transformer_v11_all_quantized.onnx')]
 for name,kind,model,file in specs:
  print('loading',name,flush=True);t=time.perf_counter()
  try:
   if kind=='rapid':engine=RapidTable(RapidTableInput(model_type=model,model_dir_or_path=ROOT/'models'/file,use_ocr=False,engine_cfg={'intra_op_num_threads':4,'inter_op_num_threads':1}))
   elif kind=='wired':engine=WiredTableRecognition(WiredTableInput(model_type=model,model_path=ROOT/'models'/file,use_cuda=False,device='cpu'))
   else:
    opt=ort.SessionOptions();opt.intra_op_num_threads=4;opt.inter_op_num_threads=1;engine=ort.InferenceSession(str(ROOT/'models'/file),sess_options=opt,providers=['CPUExecutionProvider'])
   data['models'][name]={'load_ms':ms(t),'status':'loaded','kind':kind,'file':file}
   synthetic=np.full((240,180,3),255,np.uint8)
   try:
    with contextlib.redirect_stderr(io.StringIO()):
     if kind=='rapid':engine(synthetic)
     elif kind=='wired':engine(synthetic,need_ocr=False)
     else:model_tatr(engine,synthetic)
   except Exception as e:data['models'][name]['warmup_error']=str(e)
  except Exception as e:
   data['models'][name]={'status':'load_error','error':str(e)};continue
  for row in rows:
   i=row['index']
   if i not in images:row['results'][name]={'status':'no_roi'};continue
   im,roi=images[i];x0,y0,x1,y1=roi;crop=im[y0:y1,x0:x1];t=time.perf_counter()
   try:
    with contextlib.redirect_stderr(io.StringIO()):
     if kind=='rapid':r=engine(crop);boxes=r.cell_bboxes[0];logic=r.logic_points[0]
     elif kind=='wired':r=engine(crop,need_ocr=False);boxes=r.cell_bboxes;logic=r.logic_points
     else:items=model_tatr(engine,crop);boxes=None;logic=None
    wall=ms(t);vis=im.copy();cv2.rectangle(vis,(x0,y0),(x1,y1),(0,165,255),2)
    if kind=='tatr':
     for obj in items:
      a=np.round(np.array(obj['bbox'])+[x0,y0,x0,y0]).astype(int);a[[0,2]]=np.clip(a[[0,2]],0,im.shape[1]-1);a[[1,3]]=np.clip(a[[1,3]],0,im.shape[0]-1)
      cv2.rectangle(vis,tuple(a[:2]),tuple(a[2:]),(255,100,0) if obj['class']=='column' else (0,200,0),2)
     result={'status':'returned' if items else 'empty','ms':wall,'rows':sum(a['class']=='row' for a in items),'columns':sum(a['class']=='column' for a in items),'objects':items}
    else:
     polys=tables_boxes(boxes,(x0,y0))
     for p in polys:cv2.polylines(vis,[np.round(p).astype(np.int32)],True,(255,0,255),2,cv2.LINE_AA)
     logical=None if logic is None else np.asarray(logic).tolist()
     result={'status':'returned' if polys else 'empty','ms':wall,'cell_count':len(polys),'cells':polys,'logic':logical}
    row['results'][name]=result;cv2.imencode('.jpg',vis,[cv2.IMWRITE_JPEG_QUALITY,85])[1].tofile(str(TEMP/f'{i}_{kind}_{file}.jpg'))
   except Exception as e:row['results'][name]={'status':'error','ms':ms(t),'error':str(e),'trace':traceback.format_exc()}
   OUT.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8');print(name,i,row['results'][name]['status'],round(row['results'][name].get('ms',0)),flush=True)
  del engine
 OUT.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':main()
