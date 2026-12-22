"""Train on outer envelopes of cell polygons, evaluate on held-out photos."""
from benchmark_regression import train
from benchmark_student import (ROOT,T,torch,cv2,np,old,wa,read_image,tensor,signature,
    features,nn,time,json,model,LongReceiptFallback,FairScanPaper,solve_routed,cpu,_candidate)
import sys

def path(group):
    return T/f'outer38_{group}.pt'

def fit():
    images=[]
    for record in old:
        im=read_image(ROOT/record['file'])
        h,w=im.shape[:2]
        a=record['cpu']
        box=None
        if a['cells'] and a['cols']==4 and a['state']=='candidate_supported':
            pts=np.array(a['cells']).reshape(-1,2)/[w,h]
            box=torch.tensor(np.r_[pts.min(0),pts.max(0)],dtype=torch.float32)
        images.append((tensor(im),box))
    sig=np.stack([signature(x) for x,y in images])
    for g in [-1,0,1,2]:
        held=np.stack([signature(tensor(read_image(f))) for f in wa]) if g==-1 else sig[g::3]
        samples=[(x,y) for i,(x,y) in enumerate(images) if y is not None and
                 np.abs(held-sig[i]).mean((1,2)).min()>.035]
        print(g,len(samples),flush=True)
        train('fast',*map(torch.stack,zip(*samples)),save=path(g))

if 'fit' in sys.argv:
    fit()
    sys.exit()

from fast_receipt_grid import _strokes
def detector(g):
    net=nn.Sequential(features(),nn.Sequential(nn.Conv2d(96,12,1),nn.BatchNorm2d(12),
        nn.SiLU(),nn.Flatten(),nn.Linear(12*14*10,256)))
    net.load_state_dict(torch.load(path(g),weights_only=True))
    net.eval()
    bins=(torch.arange(64)+.5)/64
    @torch.no_grad()
    def predict(im):
        h,w=im.shape[:2]
        z=net(tensor(im)[None]).reshape(4,64)
        return (z.softmax(-1)*bins).sum(-1).numpy()*[w,h,w,h]
    return predict

def rails(im,box,*,expanded=False):
    x,y,u,v=box
    width=u-x
    if width<60 or not .18<(v-y)/width<4.6:return
    if not expanded and not .28<(v-y)/width<2.85:return
    pad=.15*width
    l,t=max(0,int(x-pad)),max(0,int(y-pad))
    if expanded:t=0
    crop=im[t:(None if expanded else int(v+pad)),l:int(u+pad)]
    scale=560/width
    gray=cv2.cvtColor(cv2.resize(crop,None,fx=scale,fy=scale),cv2.COLOR_BGR2GRAY)
    ink=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,15,5)
    mask=cv2.morphologyEx(_strokes(ink.T.copy()).T,cv2.MORPH_CLOSE,np.ones((17,1),np.uint8))
    lines=[]
    for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        a,b,w,h=cv2.boundingRect(c)
        if h<.48*(v-y)*scale or w>.28*h:continue
        lines.append(np.array([a,b,a+w,b+h])/scale+[l,t,l,t])
    # Match the four-column layout, excluding nearby paper edges.
    from itertools import combinations
    if not 5<=len(lines)<=10:return
    best=1e9
    for group in combinations(sorted(lines,key=lambda r:r[0]),5):
        arr=np.array(group)
        mid=arr[:,[0,2]].mean(1)
        span=mid[-1]-mid[0]
        if span<.68*width:continue
        ratios=np.diff(mid)/span
        if min(ratios)<.045 or ratios[1]<.32:continue
        err=np.abs(ratios-[.1,.49,.16,.25]).sum()
        err+=np.abs(arr[:,[1,3]]-np.median(arr[:,[1,3]],axis=0)).sum()/width
        if err<best:best,lines=err,arr
    if best>.65:return
    top,bottom=np.median(lines[:,[1,3]],axis=0)
    if top-t<4 or t+crop.shape[0]-bottom<4:return
    if lines[-1,2]-lines[0,0]<.68*width:return
    return np.array([min(lines[:,0]),top,max(lines[:,2]),bottom])

def attempt(im,box,adaptive):
    audit={'start':time.perf_counter()}
    edges=rails(im,box) if adaptive else None
    if edges is not None:box=edges
    r=_candidate(im,[dict(xyxy=box.tolist(),score=1.)],audit)
    if r and adaptive:
        if edges is None:return None,'unconfirmed_rails'
        pts=np.array(r['cells']).reshape(-1,2)
        limits=np.array([pts[:,1].min(),pts[:,1].max()])
        pitch=(limits[1]-limits[0])/r['row_count']
        if max(abs(limits-edges[[1,3]]))>.55*pitch:return None,'end_rows'
    return r,audit['decision']

if __name__=='__main__':
    full='full' in sys.argv
    seg=model()
    paper=LongReceiptFallback(FairScanPaper())
    rows=[]
    from benchmark_student import stock
    keys=['cpu','plain','adaptive']
    for g in ([0,1,2] if full else [-1]):
        predict=detector(g)
        predict(np.zeros((640,480,3),np.uint8))
        for j in range(1 if full else 2):
            for i in (range(g,len(old),3) if full else range(4)):
                f=ROOT/old[i]['file'] if full else wa[i]
                a=old[i]['cpu'] if full else stock['data']['fast/cpu'][i]
                order=(i+j)%3
                for key in keys[order:]+keys[:order]:
                    start=time.perf_counter()
                    im=read_image(f)
                    r=None
                    decision='stock'
                    dt=None
                    if key!='cpu':
                        t=time.perf_counter()
                        box=predict(im)
                        dt=1000*(time.perf_counter()-t)
                        r,decision=attempt(im,box,key=='adaptive')
                    fast=r is not None
                    if not fast:r=solve_routed(im,cpu,seg,missing_table_fallback=paper)
                    ms=1000*(time.perf_counter()-start)
                    same=(a['state'],a['rows'],a['cols'],a['total']['state'])==(r['state'],r.get('row_count'),r.get('columns'),r['total_row']['state'])
                    gap=None
                    if same and a['cells']:
                        d=np.linalg.norm(np.array(a['cells'])-r['cells'],axis=-1)
                        gap=float(max(d[:4].max(),d[-4:].max()))
                    rows.append(dict(id=i+1,key=key,run=j,file=str(f),fast=fast,decision=decision,
                                     ms=ms,detect=dt,same=same,end_gap=gap,ref=a['rows'],actual=r.get('row_count')))
        print(g,flush=True)
        (ROOT/'reports'/('outer_full.json' if full else 'outer_wa.json')).write_text(json.dumps(rows,indent=2))
    for k in keys:
        a=[r for r in rows if r['key']==k]
        v=np.array([r['ms'] for r in a]).reshape(1 if full else 2,-1).mean(0)
        from collections import Counter
        print(k,np.percentile(v,[0,50,95,100]).round(1),Counter(r['decision'] for r in a),
              [r['id'] for r in a if not r['same']],max(r['end_gap'] or 0 for r in a))
