"""Single-process screening. Each variant restores original functions after its run."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from unittest.mock import patch
from benchmark_long_routes import *
import fast_receipt_grid as fast
import long_receipt_grid as paper_module
import printed_rule_grid as grid

rows=json.loads((ROOT/'reports/compact158.json').read_text())
slow=sorted(rows,key=lambda r:-r['ms'])[:9]
orig_fit=pipeline.fit_grid_roi
orig_mask=pipeline.line_mask
orig_retry=pipeline._retry_grid
orig_total=pipeline.total_row
orig_long=paper_module.long_grid
orig_detect=fast._timed_detection

def features(im):
    g=cv2.cvtColor(cv2.resize(im,(96,128)),cv2.COLOR_BGR2GRAY)
    return np.array([im.shape[0]/im.shape[1],g.mean()/128,g.std()/64,
                     np.abs(np.diff(g.astype(float),axis=0)).mean()/12])

def parallel(m,img,size,tiles=False,tile_aspect=1.75):
    h,w=img.shape[:2]
    if not tiles or h<=2.65*w:return orig_mask(m,img,size,tiles,tile_aspect)
    m.inp_width=m.inp_height=size
    th=min(h,round(tile_aspect*w))
    n=min(4,1+int(np.ceil((h-th)/(th*.70))))
    th=min(h,max(th,int(np.ceil(h/(1+.7*(n-1))))))
    starts=np.rint(np.linspace(0,h-th,n)).astype(int)
    cuts=np.r_[0,(starts[:-1]+starts[1:]+th)//2,h]
    width=min(w,round(size*w/th))
    scale=width/w
    result=np.empty((round(h*scale),width),np.uint8)
    def infer(start):
        return m.infer(m.preprocess(img[start:start+th]))
    for i,mask in enumerate(pool.map(infer,starts)):
        lo,hi=round(cuts[i]*scale),round(cuts[i+1]*scale)
        y=(np.arange(lo,hi)+.5)/scale-starts[i]
        y=np.clip((y*mask.shape[0]/th).astype(int),0,mask.shape[0]-1)
        result[lo:hi]=cv2.resize(mask[y],(width,hi-lo),interpolation=cv2.INTER_NEAREST)
    return result,n

def run(r,k):
    cache={}
    events=[]
    def detect(det,im):
        cache['paper']=pool.submit(locate,im)
        events.append('parallel')
        return orig_detect(det,im)
    def reuse(im):
        return cache['paper'].result() if 'paper' in cache else locate(im)
    def total(im,b):
        if cache.get('last') is b:return cache['amount']
        cache.update(last=b,amount=orig_total(im,b))
        return cache['amount']
    def mask(m,im,size,tiles=False,tile_aspect=1.75):
        if k==3 and tiles and im.shape[0]>2.65*im.shape[1]:
            events.append('tiles')
            return parallel(m,im,size,tiles,tile_aspect)
        key=(im.ctypes.data,im.shape,size,tiles,tile_aspect)
        if k==2 and key in cache:
            events.append('mask')
            return cache[key][1]
        out=orig_mask(m,im,size,tiles,tile_aspect)
        if k==2:cache[key]=(im,out)
        return out
    def gray(im,rot):
        key=(im.ctypes.data,im.shape,rot)
        if key not in cache:cache[key]=cv2.cvtColor(np.rot90(im,rot),cv2.COLOR_BGR2GRAY)
        return cache[key]
    def retry(im,d,m,b,fold):
        if b['reasons']==['table_end_uncertain']:
            events.append('bottom')
            l,t,u,v=b['roi']
            region=[l,max(t,v-round((u-l)*.65)),u,v]
            part=orig_fit(im,m,region,[],resolution=448,align_ink=True)
            if part['state']=='candidate_supported' and part['columns']==b['columns']:
                n=part['columns']
                cut=len(b['cells'])-len(part['cells'])
                if cut>=0 and np.max(abs(np.array(b['cells'][cut:cut+n])[:,:9]-np.array(part['cells'][:n])[:,:9]))<2:
                    test=dict(b,cells=b['cells'][:cut]+part['cells'],state='candidate_supported',reasons=[])
                    if orig_total(im,test)['state']=='boxed_candidate':
                        events.append('joined')
                        return test
        return orig_retry(im,d,m,b,fold)
    def fit(im,m,roi,edges,**kw):
        b=kw.get('result')
        if b is not None and b.get('route')=='picodet' and not edges and 'resolution' not in kw:
            l,t,u,v=roi
            aspect=(v-t)/(u-l)
            if k==6 and aspect>2.65:
                pad=round((u-l)/6)
                box=[max(0,l-pad),max(0,t-pad),min(im.shape[1],u+pad),min(im.shape[0],v+pad)]
                if (box[3]-box[1])<=2.65*(box[2]-box[0]):
                    events.append('expand')
                    trial=orig_fit(im,m,box,[],resolution=768,align_ink=True)
                    if trial['state']=='candidate_supported' and orig_total(im,trial)['state']=='boxed_candidate':
                        b.update(trial,route='picodet_retry')
                        return b
            if k==5 and aspect>1.25:
                g=cv2.cvtColor(cv2.resize(im[t:v,l:u],(160,224)),cv2.COLOR_BGR2GRAY)
                if np.mean(cv2.subtract(cv2.blur(g,(1,9)),g))<14:
                    events.append('resolution')
                    kw.update(resolution=768,align_ink=True,tile_aspect=1.45)
            if k==7:
                x=features(im)
                ids=sorted((np.linalg.norm(f-x),i) for i,f in train.items() if i!=r['id'])[:5]
                if sum(labels[i] for _,i in ids)>=3:
                    events.append('knn')
                    kw.update(resolution=768,align_ink=True,tile_aspect=1.45)
        return orig_fit(im,m,roi,edges,**kw)
    def long(im,p,m,**kw):
        events.append('clahe')
        g=cv2.createCLAHE(2.,(12,12)).apply(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY))
        return orig_long(cv2.cvtColor(g,cv2.COLOR_GRAY2BGR),p,m,**dict(kw,resolution=640))
    with ExitStack() as stack:
        def swap(obj,name,fn):stack.enter_context(patch.object(obj,name,fn))
        if k==1:
            swap(fast,'_timed_detection',detect)
            swap(paper,'locate',reuse)
        if k==2:
            events.append('reuse')
            swap(pipeline,'total_row',total)
            swap(pipeline,'refine',lambda im,rot,*args:grid.refine(gray(im,rot),0,*args))
            swap(pipeline,'recover_rows',lambda im,rot,*args:grid.recover_rows(gray(im,rot),0,*args))
        if k in (2,3):swap(pipeline,'line_mask',mask)
        if k==4:swap(pipeline,'_retry_grid',retry)
        if k in (5,6,7):swap(pipeline,'fit_grid_roi',fit)
        if k==8:swap(paper_module,'long_grid',long)
        start=time.perf_counter()
        im=read_image(Path(r['files'][0]))
        b=solve(im,det,seg,missing_table_fallback=fb)
        if 'paper' in cache:cache['paper'].result()
        ms=round(1000*(time.perf_counter()-start),1)
        assert not det.fastest_error,det.fastest_error
        diff=[f for f in ('cells','total_row','row_count','state','partial_grid') if b.get(f)!=r.get(f)]
        return [r['id'],k,ms,events,diff]

if __name__=='__main__':
    train={r['id']:features(read_image(Path(r['files'][0]))) for r in rows if r['route'].startswith('picodet')}
    labels={r['id']:r['route']=='picodet_retry' for r in rows}
    seg=model()
    paper=FairScanPaper()
    locate=paper.locate
    fb=LongReceiptFallback(paper)
    out=[]
    with grid_runner() as (solve,det),ThreadPoolExecutor(2) as pool:
        det.table(np.zeros((640,480,3),np.uint8))
        for i,r in enumerate(slow):
            for k in ([0,1,2,3,4,5,6,7,8] if i%2==0 else list(range(8,-1,-1))):
                result=run(r,k)
                out.append(result)
            print(r['id'],flush=True)
    (ROOT/'reports/eight_routes.json').write_text(json.dumps(out))
