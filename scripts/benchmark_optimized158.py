"""Compare one pass per archive image against the previous saved grids."""
import json,time
from pathlib import Path
from batch_receipt_grid import ROOT,np,model,read_image,grid_runner,LongReceiptFallback,FairScanPaper
reports=ROOT/'reports'
import sys
compact = '--compact' in sys.argv
early = '--early' in sys.argv
rails = '--rails' in sys.argv
limit = '--limit' in sys.argv
four = '--four' in sys.argv
data=json.loads((reports/('limit158_4threads.json' if four else 'rails158.json' if limit else 'early158.json' if rails else 'compact158.json' if early else 'optimized158.json' if compact else 'projects35_36.json')).read_text())
seg=model(threads=12) if limit else model()
fb=LongReceiptFallback(FairScanPaper())
out=[]
with grid_runner() as (solve,det):
 blank=np.zeros((640,480,3),np.uint8)
 det.table(blank)
 det.fastest.solve(blank)
 seg.infer(seg.preprocess(blank))
 for a in data:
  t=time.perf_counter()
  im=read_image(Path(a['files'][0]))
  u=time.perf_counter()
  r=solve(im,det,seg,missing_table_fallback=fb)
  ms=round((time.perf_counter()-t)*1000,2)
  assert not det.fastest_error,det.fastest_error
  diff=[k for k in ('cells','state','row_count','total_row','partial_grid','roi') if a.get(k)!=r.get(k)]
  if diff or a['ms']>450:print(a['id'],a['ms'],ms,diff,r['state'],r.get('retry_skipped'),flush=True)
  out.append(dict(id=a['id'],files=a['files'],projects=a['projects'],before=a['ms'],ms=ms,read=(u-t)*1000,diff=diff,**r))
(reports/('four158.json' if four else 'limit158.json' if limit else 'rails158.json' if rails else 'early158.json' if early else 'compact158.json' if compact else 'optimized158.json')).write_text(json.dumps(out,default=str))
for k in ['before','ms']:
 print(k,np.percentile([r[k] for r in out],[50,95,100]),sum(r[k] for r in out))
