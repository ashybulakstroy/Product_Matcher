"""One-pass per photo per path: PicoDet -> direct-fit -> audit -> geometry fallback.
Experimental: uses copied project-18 geometry under App/, without modifying source project.
"""
import os,sys,json,time,math,traceback
from pathlib import Path
import cv2,numpy as np,onnxruntime as ort
ROOT=Path(__file__).resolve().parent.parent;sys.path.insert(0,str(ROOT));sys.path.insert(0,str(ROOT/'scripts'));sys.path.insert(0,str(ROOT/'App'/'grid'))
from receipt_roi_validator import ReceiptValidator
from App.geometry.autogrid_gridrefine_v3.fitter import fit_grid
from App.geometry.grid_completeness import audit_printed_rows
from App.geometry.service import build_grid
TEMP=Path(os.environ['TEMP'])/'grid_picodet_direct_once';TEMP.mkdir(exist_ok=True)
cv2.setNumThreads(4)

def elapsed(t):return (time.perf_counter()-t)*1000

def detect_tiles(det,im):
 h,w=im.shape[:2];frags=[];calls=[]
 for sy,ey in [(0,int(h*.6)),(int(h*.2),int(h*.8)),(int(h*.4),h)]:
  t=time.perf_counter();boxes=det.table(im[sy:ey]);calls.append(elapsed(t))
  for b in boxes:b['xyxy'][1]+=sy;b['xyxy'][3]+=sy;frags.append(b)
 if len(frags)!=3:return None,calls
 c=np.asarray([x['xyxy'] for x in frags]);o=c[np.argsort(c[:,1])]
 if max(c[:,0])>=min(c[:,2]) or not all(o[j,3]>=o[j+1,1] for j in range(2)):return None,calls
 return {'xyxy':[float(c[:,0].min()),float(c[:,1].min()),float(c[:,2].max()),float(c[:,3].max())],'score':min(x['score'] for x in frags)},calls

def padded(box,w,h,extra=10):
 x1,y1,x2,y2=box;return [max(0,math.floor(x1-extra)),max(0,math.floor(y1-extra)),min(w,math.ceil(x2+extra)),min(h,math.ceil(y2+extra))]

def nodes_from_fit(r,roi):
 x0,y0,x1,y1=roi;xref=int(x0+.45*(x1-x0));yref=int(y0+.52*(y1-y0));out=[]
 for y0ref,hc in zip(r['h_positions'],r['h_curves']):
  row=[]
  for x0ref,vc in zip(r['v_positions'],r['v_curves']):
   x=float(x0ref);y=float(y0ref)
   for _ in range(12):y=float(np.polyval(hc,(x-xref)/500));x=float(np.polyval(vc,(y-yref)/500))
   row.append([x,y])
  out.append(row)
 return np.asarray(out,float)

def gate(image,roi,result):
 if result.get('status')!='CURVES_FITTED':return False,'fit_'+str(result.get('status')),None
 hp=result.get('h_positions',[]);vp=result.get('v_positions',[]);x0,y0,x1,y1=roi
 if len(hp)<3 or len(vp)!=5:return False,'boundary_count',None
 if min(np.diff(hp))<8 or max(np.diff(hp))>.5*(y1-y0):return False,'horizontal_spacing',None
 if min(np.diff(vp))<=4:return False,'vertical_spacing',None
 try:
  nodes=nodes_from_fit(result,roi)
  if not np.isfinite(nodes).all():return False,'invalid_intersections',None
  if (np.diff(nodes[:,:,0],axis=1)<=4).any() or (np.diff(nodes[:,:,1],axis=0)<=4).any():return False,'crossing_lines',None
  if (nodes[:,:,0].min()<x0+4 or nodes[:,:,0].max()>x1-4 or nodes[:,:,1].min()<y0+4 or nodes[:,:,1].max()>y1-4):return False,'grid_hits_roi_edge',None
  crop=image[y0:y1,x0:x1];local=nodes-np.array([x0,y0]);ok,info=audit_printed_rows(crop,local,paper_bbox=None)
  return (True,'audit_pass',info) if ok else (False,'audit_'+str(info.get('reason')),info)
 except Exception as exc:return False,'gate_exception_'+type(exc).__name__,None

def baseline(im):
 t=time.perf_counter()
 try:
  r,overlay,g=build_grid(im,rectify=False);return {'status':'returned','method':g.get('method'),'h':len(r.ys),'v':len(r.xs),'rows':max(0,len(r.ys)-1),'ms':elapsed(t)},overlay
 except Exception as e:return {'status':'failed','error':type(e).__name__+': '+str(e),'ms':elapsed(t)},None

def run(det,im):
 start=time.perf_counter();h,w=im.shape[:2];times={};t=time.perf_counter();boxes=det.table(im);times['picodet_ms']=elapsed(t);tile_calls=[]
 if len(boxes)==0:
  t=time.perf_counter();candidate,tile_calls=detect_tiles(det,im);times['tile_total_ms']=elapsed(t);boxes=[candidate] if candidate else []
 attempts=[];fast_overlay=None;accepted=False;f=None
 if len(boxes)==1:
  for extra in [10, max(26,round(.04*(boxes[0]['xyxy'][2]-boxes[0]['xyxy'][0])))]:
   roi=padded(boxes[0]['xyxy'],w,h,extra);t=time.perf_counter()
   try:
    f=fit_grid(im,roi,relaxed_horizontal_support=False,anchor_right=False);fit_ms=elapsed(t);fast_overlay=f.get('overlay');t=time.perf_counter();ok,why,audit=gate(im,roi,f);gate_ms=elapsed(t)
    attempts.append({'pad_px':extra,'roi':roi,'fit_ms':fit_ms,'gate_ms':gate_ms,'status':f.get('status'),'h':f.get('horizontal_boundaries'),'v':f.get('vertical_boundaries'),'h_positions':f.get('h_positions',[]),'v_positions':f.get('v_positions',[]),'passed':ok,'reason':why,'audit':audit})
    if ok:accepted=True;break
   except Exception as exc:attempts.append({'pad_px':extra,'roi':roi,'fit_ms':elapsed(t),'passed':False,'reason':'fit_exception_'+type(exc).__name__});break
 elif len(boxes)>1:attempts.append({'passed':False,'reason':'multiple_table_boxes'})
 else:attempts.append({'passed':False,'reason':'table_not_found'})
 if fast_overlay is None:fast_overlay=im.copy()
 if len(boxes)==1:
  for j,attempt in enumerate(attempts[-1:]):
   if attempt.get('roi'):
    x0,y0,x1,y1=attempt['roi'];cv2.rectangle(fast_overlay,(x0,y0),(x1,y1),(0,165,255),max(2,w//400))
 if accepted:
  result={'status':'fast_candidate','rows':max(0,f['horizontal_boundaries']-1),'h':f['horizontal_boundaries'],'v':f['vertical_boundaries']};out_overlay=fast_overlay
 else:
  slow,slow_overlay=baseline(im);times['fallback_ms']=slow['ms'];result={'status':'fallback_'+slow['status'],'fallback':slow,'rows':slow.get('rows'),'h':slow.get('h'),'v':slow.get('v')};out_overlay=slow_overlay
 times['total_ms']=elapsed(start)
 return {'result':result,'boxes':boxes,'attempts':attempts,'timings_ms':times,'tile_calls_ms':tile_calls},fast_overlay,out_overlay

inventory=json.loads((ROOT/'data/dataset_inventory.json').read_text(encoding='utf8'))['images']
t=time.perf_counter();det=ReceiptValidator(threads=4);load=elapsed(t)
# One synthetic warm-up, no receipt is evaluated twice within either measured path.
synth=np.full((240,180,3),255,np.uint8);det.table(synth)
try:fit_grid(synth,[0,0,180,240]);build_grid(synth,rectify=False)
except Exception:pass
output={'setup':{'warmup':'synthetic blank image only','runs_per_photo_per_path':1,'threads':4,'picodet_load_ms':load,'sources':'53 inventory files plus one blank; byte duplicates possible','ocr':False,'fallback':'App.geometry.service.build_grid with rectify=False','gate':'five vertical rails; >=3 horizontal; ROI edge, spacing and node checks; independent printed-line audit restricted to ROI','retry':'one expanded box, only after fast gate failure','copy_of_project18_logic':'fit_grid, audit_printed_rows and build_grid from local App copy, explicitly benchmarked in isolation'},'images':[]}
for i in range(54):
 item=inventory[i];t=time.perf_counter();im=cv2.imdecode(np.fromfile(str(ROOT/item['path']),np.uint8),1);read=elapsed(t);old,old_img=baseline(im);new,fast_img,new_img=run(det,im)
 for label,img in [('baseline',old_img),('fast_attempt',fast_img),('final',new_img)]:
  if img is not None:cv2.imencode('.jpg',img,[cv2.IMWRITE_JPEG_QUALITY,84])[1].tofile(str(TEMP/f'{i}_{label}.jpg'))
 row={'index':i,'sha256':item['sha256'],'path':item['path'],'read_ms':read,'baseline':old,'proposed':new,'images':{'baseline':old_img is not None,'fast_attempt':fast_img is not None,'final':new_img is not None}}
 output['images'].append(row);(ROOT/'reports/однопроходный_эксперимент_сетки_данные.json').write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf8')
 print(i,'old',old['status'],round(old['ms']),'new',new['result']['status'],round(new['timings_ms']['total_ms']),'reason',new['attempts'][-1]['reason'],'rows',old.get('rows'),new['result'].get('rows'),flush=True)
