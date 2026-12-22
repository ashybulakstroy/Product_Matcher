"""Screen internet models and UNet input resolutions against saved successful results.

Uses only saved coordinates/maps from project 18, never its code or recognition.
PicoDet ROIs and timings are reused from previous runs; model timings are new.
"""
import contextlib,io,json,os,sys,time,traceback
from pathlib import Path
os.environ.setdefault('OMP_NUM_THREADS','4')
import cv2,numpy as np,onnxruntime as ort
ROOT=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'App'/'grid')]
from wired_table_rec.main import WiredTableInput,WiredTableRecognition
from wired_table_rec.utils.utils import OrtInferSession
from benchmark_structure_candidates import model_tatr,tables_boxes
from compare_saved_successful_grids import extract_reference,predicted_cells,evaluate

TMP=Path(os.environ['TEMP'])/'grid_more_models';OUT=ROOT/'reports/новые_механизмы_сетки_данные.json'
def elapsed(t):return (time.perf_counter()-t)*1000
def ort_session(p):
 o=ort.SessionOptions();o.intra_op_num_threads=4;o.inter_op_num_threads=1
 return ort.InferenceSession(str(p),sess_options=o,providers=['CPUExecutionProvider'])
def rtdetr(session,img):
 h,w=img.shape[:2];rgb=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
 arr=np.ascontiguousarray((cv2.resize(rgb,(640,640),interpolation=cv2.INTER_CUBIC).astype(np.float32)/255).transpose(2,0,1)[None])
 raw,count=session.run(None,{'image':arr,'im_shape':np.array([[640,640]],np.float32),'scale_factor':np.array([[640/h,640/w]],np.float32)})
 raw=np.asarray(raw)[:int(count[0])];return [[float(x) for x in row[2:6]] for row in raw if row[0]>=0 and row[1]>.5]
def main():
 cv2.setNumThreads(4);TMP.mkdir(exist_ok=True)
 inv=json.loads((ROOT/'data/dataset_inventory.json').read_text(encoding='utf8'))['images'];refs=json.loads((ROOT/'reports/успешные_результаты_18_индекс.json').read_text(encoding='utf8'))['results']
 a=json.loads((ROOT/'reports/модели_структуры_данные.json').read_text(encoding='utf8'))['images'];b=json.loads((ROOT/'reports/модели_дополнительные_эталонные_чеки.json').read_text(encoding='utf8'))['images'];previous={x['index']:x for x in a};previous.update({x['index']:x for x in b})
 images={};out={'setup':{'engine':'CPUExecutionProvider','onnx_threads':4,'opencv_threads':4,'warmup':'synthetic image only','model_runs_per_image':1,'roi':'previously measured PicoDet ROI and timing; no repeat of detector',
  'reference':'saved project-18 outputs only; no project-18 code or OCR executed','warning':'IoU comparison is field crop proxy, not line-accurate independent ground truth; end-to-end time excludes read, orientation, grid audit, load and output'},'cases':[],'candidates':{}}
 for x in refs:
  i=x['index'];im=cv2.imdecode(np.fromfile(str(ROOT/inv[i]['path']),np.uint8),1);orig=previous[i];cells,rotation,err=extract_reference(x,im)
  row={'index':i,'sha256':inv[i]['sha256'],'reference':cells,'rotation':rotation,'roi':orig.get('roi'),'pico_ms':orig['pico_ms'],'results':{}};out['cases'].append(row);images[i]=im
 specs=[('UNet 512','unet','unet.onnx',512),('UNet 640','unet','unet.onnx',640),('UNet 768','unet','unet.onnx',768),('UNet 896','unet','unet.onnx',896),('TATR original INT8','tatr','tatr_original_int8.onnx',None),('TATR v1.1 pub INT8','tatr','tatr_v11_pub_int8.onnx',None),('TATR v1.1 fin INT8','tatr','tatr_v11_fin_int8.onnx',None),('RT-DETR wired','rtdetr','rtdetr_wired.onnx',None),('RT-DETR wireless','rtdetr','rtdetr_wireless.onnx',None)]
 for name,kind,file,size in specs:
  path=ROOT/'models'/file;t=time.perf_counter();print('model',name,flush=True)
  if not path.exists():out['candidates'][name]={'status':'missing_model','file':file};continue
  try:
   if kind=='unet':
    engine=WiredTableRecognition(WiredTableInput(model_type='unet',model_path=path,use_cuda=False,device='cpu'))
    engine.table_structure.session=OrtInferSession({'model_path':str(path),'use_cuda':False,'intra_op_num_threads':4,'inter_op_num_threads':1})
    engine.table_structure.inp_width=size;engine.table_structure.inp_height=size
   else:engine=ort_session(path)
   out['candidates'][name]={'status':'loaded','kind':kind,'file':file,'input_size':size,'load_ms':elapsed(t)}
   synthetic=np.full((240,180,3),255,np.uint8)
   try:
    with contextlib.redirect_stderr(io.StringIO()):
     if kind=='unet':engine(synthetic,need_ocr=False)
     elif kind=='tatr':model_tatr(engine,synthetic)
     else:rtdetr(engine,synthetic)
   except Exception as e:out['candidates'][name]['warmup_error']=str(e)
  except Exception as e:out['candidates'][name]={'status':'load_error','error':str(e)};continue
  for row in out['cases']:
   i=row['index'];im=images[i];roi=row['roi'];result={'status':'no_roi'};pred=[]
   if roi:
    x0,y0,x1,y1=roi;crop=im[y0:y1,x0:x1];t=time.perf_counter()
    try:
     with contextlib.redirect_stderr(io.StringIO()):
      if kind=='unet':
       z=engine(crop,need_ocr=False);pred=tables_boxes(z.cell_bboxes,(x0,y0))
      elif kind=='tatr':
       z=model_tatr(engine,crop);pred=predicted_cells({'status':'returned','objects':z},roi,im.shape,'Table Transformer v1.1 INT8')
      else:
       z=rtdetr(engine,crop);pred=tables_boxes(z,(x0,y0))
     model_ms=elapsed(t);result={'status':'returned' if pred else 'empty','model_ms':model_ms,'prediction_count_all':len(pred)}
    except Exception as e:result={'status':'error','model_ms':elapsed(t),'error':type(e).__name__+': '+str(e)}
   metrics=evaluate(row['reference'],pred);result.update(metrics);row['results'][name]=result
   vis=im.copy()
   for poly in pred:cv2.polylines(vis,[np.rint(poly).astype(np.int32)],True,(255,0,255),2,cv2.LINE_AA)
   for ref in row['reference']:cv2.polylines(vis,[np.rint(ref['poly']).astype(np.int32)],True,(0,200,0),2,cv2.LINE_AA)
   cv2.imencode('.jpg',vis,[cv2.IMWRITE_JPEG_QUALITY,82])[1].tofile(str(TMP/f'{i}_{specs.index((name,kind,file,size))}.jpg'))
   OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
   print(i,result['status'],round(result.get('model_ms',0)),f"{result.get('matched_fields',0)}/{result.get('reference_fields',0)}",flush=True)
  del engine
 OUT.write_text(json.dumps(out,ensure_ascii=False,indent=2),encoding='utf8')
if __name__=='__main__':main()
