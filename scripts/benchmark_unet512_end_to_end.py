"""Single live run: file decode -> PicoDet -> UNet 512 -> mapped candidate cells.

Saved project-18 coordinates are used offline for measurement only. No project-18
code or OCR is run; no grid-quality gate or hard deadline is implemented here.
"""
import argparse,contextlib,io,json,math,os,sys,time
from pathlib import Path
import cv2,numpy as np
ROOT=Path(__file__).resolve().parent.parent;sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'App'/'grid')]
from receipt_roi_validator import ReceiptValidator
from wired_table_rec.main import WiredTableInput,WiredTableRecognition
from wired_table_rec.utils.utils import OrtInferSession
from benchmark_structure_candidates import tables_boxes
from compare_saved_successful_grids import extract_reference,evaluate
OUT=ROOT/'reports/unet512_живой_прогон_данные.json'
def ms(t):return (time.perf_counter()-t)*1000
def main():
 parser=argparse.ArgumentParser();parser.add_argument('--disable-rotation-fix',action='store_true');parser.add_argument('--disable-enhancement',action='store_true');args=parser.parse_args()
 outfile=OUT if not (args.disable_rotation_fix or args.disable_enhancement) else ROOT/('reports/unet512_вариант_'+('no_rotation' if args.disable_rotation_fix else 'no_enhance')+'_данные.json')
 cv2.setNumThreads(4);inv=json.loads((ROOT/'data/dataset_inventory.json').read_text(encoding='utf8'))['images'];refs=json.loads((ROOT/'reports/успешные_результаты_18_индекс.json').read_text(encoding='utf8'))['results']
 t=time.perf_counter();det=ReceiptValidator(threads=4);engine=WiredTableRecognition(WiredTableInput(model_type='unet',model_path=ROOT/'models/unet.onnx',use_cuda=False,device='cpu'));engine.table_structure.session=OrtInferSession({'model_path':str(ROOT/'models/unet.onnx'),'use_cuda':False,'intra_op_num_threads':4,'inter_op_num_threads':1});engine.table_structure.inp_width=engine.table_structure.inp_height=512;load=ms(t)
 blank=np.full((240,180,3),255,np.uint8);det.table(blank)
 try:
  with contextlib.redirect_stderr(io.StringIO()):engine(blank,need_ocr=False)
 except Exception:pass
 data={'setup':{'models_load_ms':load,'warmup':'synthetic image only','run_per_file':1,'includes':['read/decode','PicoDet','ROI computation','UNet preprocessing/inference/postprocessing','candidate cell mapping'],'excludes':['model loading','grid validation','orientation correction','serialization or transport','OCR'],'threads':4,'rotation_fix':not args.disable_rotation_fix,'enhance_box_line':not args.disable_enhancement,'reference':'saved project18 results read only, compared after timing; not part of pipeline'},'cases':[]}
 for ref in refs:
  i=ref['index'];start=time.perf_counter();t=time.perf_counter();im=cv2.imdecode(np.fromfile(str(ROOT/inv[i]['path']),np.uint8),1);read=ms(t);t=time.perf_counter();boxes=det.table(im);det_ms=ms(t);pred=[];model_ms=None;status='no_roi'
  if len(boxes)==1:
   b=boxes[0]['xyxy'];h,w=im.shape[:2];pad=max(26,round(.04*(b[2]-b[0])));roi=[max(0,math.floor(b[0]-pad)),max(0,math.floor(b[1]-pad)),min(w,math.ceil(b[2]+pad)),min(h,math.ceil(b[3]+pad))];x0,y0,x1,y1=roi;t=time.perf_counter()
   try:
    with contextlib.redirect_stderr(io.StringIO()):r=engine(im[y0:y1,x0:x1],need_ocr=False,rotated_fix=not args.disable_rotation_fix,enhance_box_line=not args.disable_enhancement)
    pred=tables_boxes(r.cell_bboxes,(x0,y0));model_ms=ms(t);status='returned' if pred else 'empty'
   except Exception as e:model_ms=ms(t);status='error_'+type(e).__name__
  total=ms(start);reference,rot,err=extract_reference(ref,im);eval_result=evaluate(reference,pred)
  row={'index':i,'status':status,'timings_ms':{'read_decode':read,'picodet':det_ms,'model_and_map':model_ms,'total':total},'evaluation':eval_result,'orientation_to_reference':rot};data['cases'].append(row)
  outfile.write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf8');print(i,status,round(total),eval_result['matched_fields'],'/',eval_result['reference_fields'],flush=True)
if __name__=='__main__':main()
