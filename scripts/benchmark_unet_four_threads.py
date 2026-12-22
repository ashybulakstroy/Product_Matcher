"""Benchmark Wired UNet with explicit 4-thread ONNX Runtime on saved PicoDet ROIs."""
import contextlib,io,json,os,sys,time
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from wired_table_rec.main import WiredTableInput,WiredTableRecognition
from wired_table_rec.utils.utils import OrtInferSession
from benchmark_structure_candidates import tables_boxes
PATH=ROOT/'reports/модели_структуры_данные.json';TEMP=Path(os.environ['TEMP'])/'grid_structure_screen'
def ms(t):return (time.perf_counter()-t)*1000
def main():
 cv2.setNumThreads(4);d=json.loads(PATH.read_text(encoding='utf8'));inv=json.loads((ROOT/'data/dataset_inventory.json').read_text(encoding='utf8'))['images'];t=time.perf_counter()
 engine=WiredTableRecognition(WiredTableInput(model_type='unet',model_path=ROOT/'models/unet.onnx',use_cuda=False,device='cpu'))
 engine.table_structure.session=OrtInferSession({'model_path':str(ROOT/'models/unet.onnx'),'use_cuda':False,'intra_op_num_threads':4,'inter_op_num_threads':1})
 load=ms(t);dummy=np.full((240,180,3),255,np.uint8)
 try:
  with contextlib.redirect_stderr(io.StringIO()):engine(dummy,need_ocr=False)
 except Exception:pass
 name='UNet CPU 4';d['models'][name]={'kind':'wired4','file':'unet.onnx','status':'loaded','load_ms':load,'note':'explicit 4 threads; ROI and PicoDet timing from previous run, not concurrent measurement'}
 for row in d['images']:
  i=row['index'];im=cv2.imdecode(np.fromfile(str(ROOT/inv[i]['path']),np.uint8),1);h,w=im.shape[:2];roi=row.get('roi')
  if not roi:
   row['results'][name]={'status':'no_roi'};continue
  x0,y0,x1,y1=roi;t=time.perf_counter()
  try:
   with contextlib.redirect_stderr(io.StringIO()):r=engine(im[y0:y1,x0:x1],need_ocr=False)
   wall=ms(t);polys=tables_boxes(r.cell_bboxes,(x0,y0));logical=None if r.logic_points is None else np.asarray(r.logic_points).tolist()
   row['results'][name]={'status':'returned' if polys else 'empty','ms':wall,'cell_count':len(polys),'cells':polys,'logic':logical}
   vis=im.copy();cv2.rectangle(vis,(x0,y0),(x1,y1),(0,165,255),2)
   for p in polys:cv2.polylines(vis,[np.round(p).astype(np.int32)],True,(255,0,255),2,cv2.LINE_AA)
   cv2.imencode('.jpg',vis,[cv2.IMWRITE_JPEG_QUALITY,85])[1].tofile(str(TEMP/f'{i}_wired4_unet.onnx.jpg'))
  except Exception as e:row['results'][name]={'status':'error','error':str(e),'ms':ms(t)}
  PATH.write_text(json.dumps(d,ensure_ascii=False,indent=2),encoding='utf8');print(i, row['results'][name]['status'],round(row['results'][name]['ms']),flush=True)
if __name__=='__main__':main()
