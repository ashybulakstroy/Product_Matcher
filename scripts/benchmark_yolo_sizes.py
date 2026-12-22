"""Paired CPU / DirectML YOLO tests. Arguments: wa or full, then cpu320 dml320 etc."""
import sys,os,json,time,random
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.venv/grid-directml'))
from benchmark_new_routes import YoloOnnx,T,cv2,np,FastDetector,solve_routed,read_image,model,FairScanPaper,LongReceiptFallback
import onnxruntime as ort

class Detector(YoloOnnx):
 def __init__(self,key):
  self.size=int(key[3:])
  path=ROOT/'models'/('yolo26n-tablebank.onnx' if self.size==640 else f'yolo26n-tablebank-{self.size}.onnx')
  opts=ort.SessionOptions()
  opts.intra_op_num_threads=4
  opts.inter_op_num_threads=1
  opts.log_severity_level=3
  opts.add_session_config_entry('session.intra_op.allow_spinning','0')
  providers=['CPUExecutionProvider']
  if key.startswith('dml'):
   opts.enable_mem_pattern=False
   opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
   providers.insert(0,'DmlExecutionProvider')
  self.session=ort.InferenceSession(str(path),opts,providers=providers)
  self.session.disable_fallback()
  assert self.session.get_providers()[0]==providers[0]
  self.infer(np.zeros((3,self.size,self.size),np.uint8))

def main():
 full=sys.argv[1]=='full'
 if full:
  old=[json.loads(l) for l in (T/'grid38_installed85.jsonl').read_text().splitlines()]
  files=[Path(x['file']) for x in old];refs=[x['cpu'] for x in old]
 else:
  old=json.loads((T/'grid38_stock.json').read_text())
  files=[ROOT/'data/input'/f for f in old['files']];refs=old['data']['fast/cpu'][:4]
 assert len(files)==(85 if full else 4)
 cv2.setNumThreads(4);p=LongReceiptFallback(FairScanPaper());seg=model();cpu=FastDetector(allow_spinning=False)
 keys=sys.argv[2:];ds={k:Detector(k) for k in keys};rng=random.Random(38)
 data={k:[] for k in keys}
 print(ort.__version__,keys,flush=True)
 for j in range(1 if full else 2):
  for i,(f,a) in enumerate(zip(files,refs)):
   rng.shuffle(keys)
   for k in keys:
    d=ds[k];t=time.perf_counter();im=read_image(f);start=time.perf_counter()
    tables=d.table(im);dt=(time.perf_counter()-start)*1000
    class Cached:
     def table(self,image):return tables if image is im else d.table(image)
    r=solve_routed(im,Cached(),seg,missing_table_fallback=p) if tables else None
    native=bool(r and r['state']=='candidate_supported' and r['total_row']['state']=='boxed_candidate')
    if not native:r=solve_routed(im,cpu,seg,missing_table_fallback=p)
    ms=(time.perf_counter()-t)*1000
    same=(a['state'],a['rows'],a['cols'],a['total']['state'])==(r['state'],r.get('row_count'),r.get('columns'),r['total_row']['state'])
    gap=float(np.linalg.norm(np.array(a['cells'])-r['cells'],axis=-1).max()) if same and a['cells'] else None
    data[k].append([i+1,ms,dt,native,same,gap,r['route'],a['rows'],r.get('row_count')])
   if (i+1)%20==0:print(i+1,flush=True)
 for k,rows in data.items():
  (T/f'ys38_{sys.argv[1]}_{k}.json').write_text(json.dumps(rows))
  v=np.array([x[1] for x in rows]).reshape(-1,len(files)).mean(0)
  print(k,np.percentile(v,[0,50,95,100]).round(1),round(np.median([x[2] for x in rows]),1),sum(x[3] for x in rows),[x[0] for x in rows if not x[4]],round(max(x[5] or 0 for x in rows),2))
if __name__=='__main__':main()
