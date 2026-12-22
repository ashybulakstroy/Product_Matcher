"""Experimental U-Net retry policy. One segmenter per sequential worker."""
from benchmark_margin import (ROOT,T,old,wa,read_image,improved,detector,np,model,
    LongReceiptFallback,FairScanPaper,solve_routed,cpu,pipeline,time,json)
from repair_vertical import repair
from printed_rule_grid import mask_rules
import sys

class Retry:
    def __init__(self,seg):
        self.segmenter=seg
        self.mask=None
        self.counts=None

    def skip(self,r):
        if (r['route']!='picodet' or r['reasons']!=['grid_profile_missing']
            or r['frame_edges'] or r.get('tile_count')!=1 or self.mask is None):
            return False
        h,w=self.mask.shape
        if max(h,w)>2*min(h,w):return False
        cols=mask_rules(self.mask==2,1)
        rows=mask_rules(self.mask==1,0)
        self.counts=[sum(int(l.stop-l.start>=.70*h) for l in cols),
                     sum(int(l.stop-l.start>=.70*w) for l in rows)]
        # Preserve retries on long, ambiguous or grids with many rows.
        return self.counts[0]<5 and 3<=self.counts[1]<=12 and len(rows)>=len(cols)

def run(full):
    base=model()
    fast=model(threads=8,dynamic_block=4)
    policy=Retry(fast)
    infer=base.infer
    def remember(x):
        policy.mask=infer(x)
        return policy.mask
    base.infer=remember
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
                    base.retry_policy=policy if key=='after' else None
                    policy.mask=policy.counts=None
                    start=time.perf_counter()
                    im=read_image(f)
                    r,why=improved(im,predict(im),True)
                    mid=time.perf_counter()
                    if r is None:r=solve_routed(im,cpu,base,missing_table_fallback=paper)
                    end=time.perf_counter()
                    results.append([why,r['state'],r.get('row_count'),r.get('columns'),r['cells'],r['total_row']['state']])
                    out.append(dict(id=i+1,key=key,run=j,ms=1000*(end-start),fallback=0 if why in ('geometry','repair') else 1000*(end-mid),
                        route=r['route'],state=r['state'],rows=r.get('row_count'),counts=policy.counts,
                        skip=r.get('retry_skipped'),retry=r['timings_ms'].get('retry')))
                for item in out[-2:]:item['same']=results[0]==results[1]
        print(g,flush=True)
    dest=ROOT/'reports'/('retry_full.json' if full else 'retry_wa.json')
    dest.write_text(json.dumps(out,indent=2))
    for key in ('before','after'):
        a=[r for r in out if r['key']==key]
        v=np.array([r['ms'] for r in a]).reshape(1 if full else 2,-1).mean(0)
        print(key,np.percentile(v,[0,50,95,100]).round(1),[r['id'] for r in a if not r['same']])
        fb=[r['fallback'] for r in a if r['fallback']]
        if fb:print(len(fb),np.percentile(fb,[50,95,100]).round(1),[(r['id'],round(r['ms']),r['counts'],r['skip']) for r in a if r['retry']])
if __name__=='__main__':run('full' in sys.argv)

