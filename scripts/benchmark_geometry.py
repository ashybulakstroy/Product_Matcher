"""Compare the installed grid with a saved printed_rule_grid module."""
from benchmark_integrated import grid_runner,model,LongReceiptFallback,FairScanPaper,T,ROOT,read_image,json,np,Path,time
import importlib.util,sys
import printed_rule_grid as current
import fast_receipt_grid as fast
import fastest_grid as outer
import receipt_grid_pipeline as pipeline

def use(module):
    fast.grid=outer.grid=module
    for name in ('refine','trace','recover_rows','map_cells','polygon_grid'):
        setattr(pipeline,name,getattr(module,name))

def run(full,source):
    spec=importlib.util.spec_from_file_location('previous_grid',source)
    prev=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(prev)
    files=([Path(json.loads(l)['file']) for l in (T/'grid38_installed85.jsonl').read_text().splitlines()] if full else
        [ROOT/'data/input'/f for f in json.loads((T/'grid38_stock.json').read_text())['files']])
    seg=model()
    paper=LongReceiptFallback(FairScanPaper())
    out=[]
    with grid_runner() as (solve,det):
        blank=np.zeros((640,480,3),np.uint8)
        det.table(blank)
        det.fastest.solve(blank)
        for j in range(1 if full else 2):
            for i,f in enumerate(files):

                pair=[]
                for m in ((current,prev) if (i+j)%2 else (prev,current)):
                    use(m)
                    start=time.perf_counter()
                    image=read_image(f)
                    r=solve(image,det,seg,begin=start,missing_table_fallback=paper)
                    ms=(time.perf_counter()-start)*1000
                    assert not det.fastest_error,det.fastest_error
                    pair.append(r)
                    out.append(dict(id=i+1,run=j,key='new' if m is current else 'old',ms=ms,
                        fast=r['routing']['decision']=='fastest_grid',attempt=r['routing']['fastest_ms'],route=r['route']))
                a,b=pair
                same=all(a.get(k)==b.get(k) for k in ('state','row_count','columns','route','cells','total_row'))
                for rec in out[-2:]:rec['same']=same
                if not same:print('diff',i+1,a.get('row_count'),b.get('row_count'),flush=True)
    use(current)
    (ROOT/'reports'/('geometry85.json' if full else 'geometry_wa.json')).write_text(json.dumps(out,indent=2))
    for k in ['old','new']:
        a=[r for r in out if r['key']==k]
        v=np.array([r['ms'] for r in a]).reshape(-1,len(files)).mean(0)
        print(k,np.percentile(v,[0,50,95,100]).round(1),sum(r['fast'] for r in a),sum(r['same'] for r in a),np.median([r['attempt'] for r in a if r['fast']]))
if __name__=='__main__':run(sys.argv[1]=='full',sys.argv[2])

