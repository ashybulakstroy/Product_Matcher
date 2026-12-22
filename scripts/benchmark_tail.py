"""Paired benchmark against a saved pre-optimization printed_rule_grid.py."""
from benchmark_margin import (ROOT,T,old,wa,stock,read_image,improved,detector,np,model,
    LongReceiptFallback,FairScanPaper,solve_routed,cpu,pipeline,time,json)
import printed_rule_grid as grid
import importlib.util
import sys
from repair_vertical import repair

def run(full,baseline):
    spec=importlib.util.spec_from_file_location('baseline_rules',baseline)
    base=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    optimized=grid.mask_rules
    seg=model()
    paper=LongReceiptFallback(FairScanPaper())
    out=[]
    for g in ([0,1,2] if full else [-1]):
        predict=detector(g)
        predict(np.zeros((640,480,3),np.uint8))
        for j in range(1 if full else 2):
            for i in (range(g,len(old),3) if full else range(4)):
                f=ROOT/old[i]['file'] if full else wa[i]
                results=[]
                for key in (['before','after'] if (i+j)%2 else ['after','before']):
                    grid.mask_rules=optimized if key=='after' else base.mask_rules
                    pipeline.trace=grid.trace if key=='after' else base.trace
                    start=time.perf_counter()
                    im=read_image(f)
                    r,why=improved(im,predict(im),True)
                    mid=time.perf_counter()
                    fast=r is not None
                    if not fast:r=solve_routed(im,cpu,seg,missing_table_fallback=paper)
                    end=time.perf_counter()
                    results.append([why,r['state'],r.get('row_count'),r.get('columns'),r['cells'],r['total_row']['state']])
                    out.append(dict(id=i+1,key=key,run=j,ms=1000*(end-start),fallback=0 if fast else 1000*(end-mid),
                        route=r['route'],decision=why,trace=r['timings_ms'].get('trace'),retry=r['timings_ms'].get('retry')))
                for item in out[-2:]:item['same']=results[0]==results[1]
        print(g,flush=True)
    dest=ROOT/'reports'/('tail_full.json' if full else 'tail_wa.json')
    dest.write_text(json.dumps(out,indent=2))
    for key in ('before','after'):
        a=[r for r in out if r['key']==key]
        v=np.array([r['ms'] for r in a]).reshape(1 if full else 2,-1).mean(0)
        print(key,np.percentile(v,[0,50,95,100]).round(1),[r['id'] for r in a if not r['same']])
        fb=[r['fallback'] for r in a if r['fallback']]
        if fb:print(len(fb),np.percentile(fb,[50,95,100]).round(1),sorted([(round(r['ms']),r['id']) for r in a],reverse=True)[:7])

if __name__=='__main__':
    run(sys.argv[1]=='full',sys.argv[2])
