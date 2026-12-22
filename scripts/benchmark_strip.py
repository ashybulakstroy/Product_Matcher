"""Sparse strip voting for printed table boundaries on CPU."""
from benchmark_new_routes import (ROOT,T,cv2,np,FastDetector,solve_routed,read_image,
    model,FairScanPaper,LongReceiptFallback)
from fast_receipt_grid import _candidate
import time,sys,json
from pathlib import Path

def locate(im):
    h,w=im.shape[:2]
    if h>4*w:return []
    gray=cv2.cvtColor(cv2.resize(im,(512,round(h*512/w))),cv2.COLOR_BGR2GRAY)
    # Each strip votes for a dark ridge against its local background.
    contrast=cv2.subtract(cv2.blur(gray,(1,13)),gray)
    votes=cv2.resize(cv2.erode(cv2.dilate(contrast,np.ones((3,1),np.uint8)),np.ones((1,5),np.uint8)),(32,len(gray)),interpolation=cv2.INTER_AREA)
    active=cv2.dilate(votes,np.ones((11,1),np.uint8))>9
    scores=np.maximum(cv2.dilate(votes,np.ones((5,1),np.uint8)).astype(float)-5,0).clip(0,65)
    strength=cv2.GaussianBlur(scores.sum(1)[:,None],(1,9),2)
    centers=np.flatnonzero((strength==cv2.dilate(strength,np.ones((25,1),np.uint8))) & (strength>max(55,strength.max()*.26)))
    centers=max(np.split(centers,np.where(np.diff(centers)>95)[0]+1),key=len)
    if len(centers)<5:return []
    xs=np.flatnonzero(active[centers].mean(0)>.55)
    if len(xs)<15:return []
    box=np.array([max(0,16*xs[0]-18),centers[0]-6,min(512,16*(xs[-1]+1)+18),centers[-1]+6])*w/512
    return [dict(xyxy=box.tolist(),score=1.)]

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

 rows=[]
 for j in range(1 if full else 2):
  for i,(f,a) in enumerate(zip(files,refs)):
   t=time.perf_counter();im=read_image(f);start=time.perf_counter()
   tables=locate(im);dt=(time.perf_counter()-start)*1000
   audit={'start':time.perf_counter()}
   boxes=tables
   r=_candidate(im,boxes,audit)
   native=r is not None
   if not native:r=solve_routed(im,cpu,seg,missing_table_fallback=p)
   ms=(time.perf_counter()-t)*1000
   same=(a['state'],a['rows'],a['cols'],a['total']['state'])==(r['state'],r.get('row_count'),r.get('columns'),r['total_row']['state'])
   gap=float(np.linalg.norm(np.array(a['cells'])-r['cells'],axis=-1).max()) if same and a['cells'] else None
   rows.append([i+1,ms,dt,native,same,gap,r['route'],a['rows'],r.get('row_count'),f.name,audit['decision']])
 k='strip'
 if rows:
  print('picodet',np.median([a['timing'].get('picodet',0) for a in refs]),'stock',np.median([a['ms'] for a in refs]))
  (ROOT/'reports'/f'strip_{sys.argv[1]}.json').write_text(json.dumps([dict(zip('id ms search_ms fast same gap route old_rows rows file decision'.split(),r)) for r in rows],indent=2))
  (T/f'ys38_{sys.argv[1]}_{k}.json').write_text(json.dumps(rows))
  v=np.array([x[1] for x in rows]).reshape(-1,len(files)).mean(0)
  print(k,np.percentile(v,[0,50,95,100]).round(1),round(np.median([x[2] for x in rows]),1),sum(x[3] for x in rows),[x[0] for x in rows if not x[4]],round(max(x[5] or 0 for x in rows),2))
if __name__=='__main__':main()




