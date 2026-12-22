"""Benchmark YOLO416 DirectML with printed borders and stock fallback."""
from benchmark_yolo_sizes import (ROOT,T,cv2,np,FastDetector,solve_routed,read_image,
    model,FairScanPaper,LongReceiptFallback,Detector,ort)
from fast_receipt_grid import _candidate, _strokes
import sys,time,json
from pathlib import Path

def refine(im,tables):
 if len(tables)!=1:return []
 x,y,u,v=tables[0]['xyxy']
 w=u-x
 if w<60 or not .32<(v-y)/w<2.9:return []
 pad=.09*w
 l,b=max(0,int(x-pad)),max(0,int(y-pad))
 crop=im[b:int(v+pad),l:int(u+pad)]
 scale=600/crop.shape[1]
 gray=cv2.cvtColor(cv2.resize(crop,None,fx=scale,fy=scale),cv2.COLOR_BGR2GRAY)
 ink=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,15,5)
 mask=cv2.morphologyEx(_strokes(ink),cv2.MORPH_CLOSE,np.ones((1,23),np.uint8))
 lines=[(i,j,i+a,j+h) for i,j,a,h in map(cv2.boundingRect,cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]) if a>.62*w*scale and h<.12*a]
 if len(lines)<4:return []
 lines=np.array(lines)/scale+[l,b,l,b]
 box=[np.median(lines[:,0]),lines[:,1].min(),np.median(lines[:,2]),lines[:,3].max()]
 if max(abs(np.array(box)-[x,y,u,v]))>.09*w:return []
 return [dict(tables[0],xyxy=list(map(float,box)))]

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
 d=Detector('dml416')
 rows=[]
 for j in range(1 if full else 2):
  for i,(f,a) in enumerate(zip(files,refs)):
   t=time.perf_counter();im=read_image(f);start=time.perf_counter()
   tables=d.table(im);dt=(time.perf_counter()-start)*1000
   audit={'start':time.perf_counter()}
   boxes=refine(im,tables)
   r=_candidate(im,boxes,audit)
   native=r is not None
   if not native:r=solve_routed(im,cpu,seg,missing_table_fallback=p)
   ms=(time.perf_counter()-t)*1000
   same=(a['state'],a['rows'],a['cols'],a['total']['state'])==(r['state'],r.get('row_count'),r.get('columns'),r['total_row']['state'])
   gap=float(np.linalg.norm(np.array(a['cells'])-r['cells'],axis=-1).max()) if same and a['cells'] else None
   rows.append([i+1,ms,dt,native,same,gap,r['route'],a['rows'],r.get('row_count'),f.name,audit['decision']])
 k='cascade'
 if rows:
  (T/f'ys38_{sys.argv[1]}_{k}.json').write_text(json.dumps(rows))
  v=np.array([x[1] for x in rows]).reshape(-1,len(files)).mean(0)
  print(k,np.percentile(v,[0,50,95,100]).round(1),round(np.median([x[2] for x in rows]),1),sum(x[3] for x in rows),[x[0] for x in rows if not x[4]],round(max(x[5] or 0 for x in rows),2))
if __name__=='__main__':main()
