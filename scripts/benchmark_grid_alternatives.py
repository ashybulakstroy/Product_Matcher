"""WhatsApp grid screening. Requires opencv-contrib, scipy, torch and timm."""
import os, sys, json, time
from pathlib import Path
T = Path(os.environ['TEMP'])
sys.path.insert(0,str(T/'grid38cv'))
from batch_receipt_grid import ROOT, unique_cases, read_image, model, LongReceiptFallback, FairScanPaper, grid_runner
import fastest_grid as fg
from fastest_grid import grid, pipeline, cv2, np
import torch
from torch import nn
import timm
from scipy.interpolate import make_smoothing_spline

torch.set_num_threads(4)
torch.manual_seed(38)
cv2.setNumThreads(4)
wa=sorted((ROOT/'data/input').glob('WhatsApp*.jpeg'))
archive=Path('C:/Work/Prj_36_OCR2/data/output')
cache=T/'grid38_train_alt.npz'

def prepare():
    def thumb(im):
        return cv2.resize(im,(24,32),interpolation=cv2.INTER_AREA).astype(float)/255
    held=np.stack([thumb(read_image(p)) for p in wa])
    net=fg.FastestGrid()
    data=[]
    for c in unique_cases(archive):
        im=read_image(c['photo'])
        if im is None or np.abs(held-thumb(im)).mean((1,2,3)).min()<.035:
            continue
        r,_=net.solve(im)
        if not r or r['state']!='candidate_supported': continue
        pts=np.array(r['cells']).reshape(-1,32,2)
        roi=r['roi']
        x,y,u,v=roi
        a=cv2.resize(cv2.cvtColor(im[y:v,x:u],cv2.COLOR_BGR2GRAY),(192,256))
        b=np.zeros((2,128,96),np.uint8)
        for cell in np.rint((pts-[x,y])*[95/(u-x),127/(v-y)]).astype('int32'):
            for line in (cell[:9],cell[16:25]):
                cv2.polylines(b[0],[line],False,1)
                for p in line[::8]:cv2.circle(b[1],tuple(p),1,1,-1)
        data.append((a,b))
    print('training grids',len(data))
    np.savez(cache,x=np.stack([a for a,b in data]),y=np.stack([b for a,b in data]))

if __name__=='__main__' and 'prepare' in sys.argv:
    prepare()
    sys.exit()


class Heat(nn.Module):
    def __init__(self,key):
        super().__init__()
        self.key=key
        if key=='mobile':
            self.body=timm.create_model('mobileone_s0',pretrained=True,features_only=True,out_indices=(0,1,2,3,4))
            self.body.requires_grad_(False).eval()
            self.head=nn.Sequential(nn.Conv2d(1504,16,1),nn.ReLU(),nn.Conv2d(16,1,1))
        else:
            self.body=nn.Sequential(nn.Conv2d(1,8,5,2,2),nn.BatchNorm2d(8),nn.ReLU(),
                nn.Conv2d(8,16,(3,9),padding=(1,4)),nn.BatchNorm2d(16),nn.ReLU(),
                nn.Conv2d(16,16,3,padding=1),nn.BatchNorm2d(16),nn.ReLU())
            if key=='attention':
                self.att=nn.TransformerEncoderLayer(16,2,32,dropout=0,batch_first=True)
            self.head=nn.Conv2d(16,1,1)

    def forward(self,x):
        if self.key=='mobile':
            f=self.body(x.repeat(1,3,1,1))
            return self.head(torch.cat([nn.functional.interpolate(t,(64,48)) for t in f],1))
        f=self.body(x)
        if self.key=='attention':
            f=self.att(f.mean(3).transpose(1,2)).transpose(1,2).unsqueeze(-1)
        return self.head(f)

def learn(key):
    m=Heat(key)
    d=np.load(cache)
    x=(torch.Tensor(d['x'])[:,None]/255-.45)/.225
    y=torch.Tensor(d['y'])[:,int(key=='points')][:,None]
    if key=='attention':y=y.amax(3,keepdim=True)
    if key=='mobile':
        with torch.no_grad():
            x=torch.cat([torch.cat([nn.functional.interpolate(t,(64,48)) for t in m.body(z.repeat(1,3,1,1))],1) for z in x.split(4)])
        y=nn.functional.max_pool2d(y,2)
    opt=torch.optim.Adam(m.parameters(),lr=.004)
    for _ in range(80):
        idx=torch.randint(len(x),(4,))
        pred=m.head(x[idx]) if key=='mobile' else m(x[idx])
        loss=nn.functional.binary_cross_entropy_with_logits(pred,y[idx],pos_weight=torch.tensor(20 if key=='points' else 4))
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(key,loss.item(),flush=True)
    torch.save(m.state_dict(),T/('grid38_'+key+'.pt'))

keys=['lines','points','attention','mobile']
if __name__=='__main__' and 'train' in sys.argv:
    small='small' in sys.argv
    for k in ([] if small else keys):learn(k)
    sys.exit()


nets={}
@torch.inference_mode()
def mask(k,g,ink):
    h,w=g.shape
    out=np.zeros_like(g)
    if k in nets:
        z=(torch.Tensor(cv2.resize(g,(192,256)))[None,None]/255-.45)/.225
        p=nets[k](z).sigmoid()[0,0].numpy()
        if k=='points':
            p=(p>.5).mean(1,keepdims=True)
            p=(p>.06).astype('float32')
        return (cv2.resize(p,(w,h))>.5).astype('uint8')*255
    if k=='template':return fg._strokes(ink)
    if k=='lsd':
        seg=cv2.createLineSegmentDetector(0).detect(g)[0]
        if seg is not None:
            for x,y,u,v in seg.reshape(-1,4).round().astype(int):
                if abs(x-u)>30 and abs(y-v)<.12*abs(x-u):
                    cv2.line(out,(x,y),(u,v),255,2)
        return cv2.morphologyEx(out,cv2.MORPH_CLOSE,np.ones((1,16),np.uint8))
    if k.startswith('fht'):
        xp=cv2.ximgproc
        a=xp.ARO_CTR_HOR
        f=xp.FastHoughTransform(ink,cv2.CV_32S,angleRange=a).astype('float32')
        ys,xs=np.where((f==cv2.dilate(f,np.ones((9,9),np.uint8)))&(f>255*w*.45))
        for i,j in zip(xs,ys):
            x,y,u,v=map(int,xp.HoughPoint2Line((int(i),int(j)),ink,a))
            if abs(x-u)>.65*w and abs(y-v)<.12*w:cv2.line(out,(x,y),(u,v),255,2)
        return out
    s=fg._strokes(ink).reshape(h,24,-1).mean(2).astype('float32')/255
    q=cv2.GaussianBlur(s.mean(1)[:,None],(1,7),1.5)
    peaks=np.where((q==cv2.dilate(q,np.ones((9,1),np.uint8)))&(q>.25))[0]
    xs=np.arange(24)
    rng=np.random.default_rng(38)
    for y in peaks:
        lo=max(0,y-8)
        z=s[lo:y+9]
        yy=np.argmax(z-.025*abs(np.arange(len(z))[:,None]+lo-y),0)
        good=z[yy,xs]>.4
        if good.sum()<10:continue
        if k=='dp':
            d=z[:,0]
            back=[]
            penalty=.18*abs(np.subtract.outer(np.arange(len(z)),np.arange(len(z))))
            for col in z.T[1:]:
                costs=d[None,:]-penalty
                back.append(costs.argmax(1))
                d=col+costs.max(1)
            path=[d.argmax()]
            for b in reversed(back):path.append(b[path[-1]])
            curve=np.array(path[::-1])+lo
        elif k=='spline':
            curve=make_smoothing_spline(xs[good],yy[good]+lo,lam=12)(xs.clip(xs[good].min(),xs[good].max()))
        else:
            i,j=rng.choice(xs[good],(2,48))
            sel=abs(i-j)>6
            i,j=i[sel],j[sel]
            if not len(i):continue
            fits=yy[i,None]+(xs-i[:,None])*((yy[j]-yy[i])/(j-i))[:,None]
            votes=(abs(fits-yy)<2)&good
            curve=fits[votes.sum(1).argmax()]+lo
        cv2.polylines(out,[np.column_stack(((xs+.5)*w/24,curve)).round().astype('int32')],False,255,2)
    return out

def candidate(im,e,k):
    roi,edges=pipeline.area_for_table(im,dict(xyxy=e))
    x,y,u,v=roi
    if edges or not .23<(v-y)/(u-x)<4.6:return
    crop=im[y:v,x:u]
    w=int(k[3:]) if k.startswith('fht') and k[3:] else 480
    g=cv2.resize(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),(w,round(w*(v-y)/(u-x))))
    ink=cv2.adaptiveThreshold(g,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,17,6)
    l,r=(e[[0,2]]-x)*w/(u-x)
    ink[:,:max(0,int(l)-4)]=0
    ink[:,int(r)+5:]=0
    vert=fg._strokes(ink.T.copy()).T
    if k in ('template','combo'):
        profile=vert.sum(0)
        a=np.zeros_like(vert)
        for pos in [0,.10,.59,.75,1]:
            mid=round(l+(r-l)*pos)
            start=max(0,mid-16)
            j=start+profile[start:mid+17].argmax()
            if profile[j]<.18*255*(e[3]-e[1])*w/(u-x):return
            a[:,j:j+2]=255
        vert=a
    hor=mask(k,g,ink)
    shape=g.shape
    fit=grid.select_rules(grid.mask_rules(hor!=0,0),grid.mask_rules(vert!=0,1),shape,set())
    if not fit or len(fit[1])!=5:return
    rows,rails,center,error=fit
    rows,rails=grid.refine(crop,0,shape,rows,rails)
    rows=grid.recover_rows(crop,0,shape,rows,rails)
    result=pipeline.blank_result()
    result.update(roi=roi,route='geometry',receipt_length='unknown')
    pipeline._finalize_grid(result,rows,rails,shape,roi,0,error,edges)
    if result['state']!='candidate_supported':return
    pts=np.array(result['cells']).reshape(-1,2)
    limits=np.array([pts[:,1].min(),pts[:,1].max()])
    if max(abs(limits-e[[1,3]]))>.55*np.ptp(limits)/result['row_count']:return
    result['total_row']=pipeline.total_row(im,result)
    if result['total_row']['state']=='boxed_candidate':return result

class Trial:
    def __init__(self,net,key):
        self.net,self.key=net,key
    def solve(self,im):
        h,w=im.shape[:2]
        x=np.ascontiguousarray(cv2.resize(im,(160,224)).transpose(2,0,1)[None],dtype=np.float32)/255
        box=self.net.session.run(['bounds'],{'image':x})[0]*[w,h,w,h]
        e=fg.rails(im,box)
        if e is None:e=fg.rails(im,box,expanded=True)
        if e is None:return None,'rails'
        res=candidate(im,e,self.key)
        return res,'accepted' if res else 'rejected'


def bench():
    small='small' in sys.argv
    for k in ([] if small else keys):
        m=Heat(k)
        m.load_state_dict(torch.load(T/('grid38_'+k+'.pt'),weights_only=True))
        nets[k]=m.eval()
    methods=['base','scan','template','combo','lsd','dp','spline','fht']+keys
    if small:methods=['base','fht352','fht384','fht416','fht448']
    seg=model()
    paper=LongReceiptFallback(FairScanPaper())
    records=[]
    ref={}
    with grid_runner() as (solve,det):
        net=det.fastest
        blank=np.zeros((640,480,3),np.uint8)
        det.table(blank)
        net.solve(blank)
        for k in methods[1:]:mask(k,blank[:,:,0].copy(),blank[:,:,0].copy())
        for run in range(2):
            for i,path in enumerate(wa):
                for k in methods[::1-2*run]:
                    det.fastest=net if k=='base' else Trial(net,k)
                    start=time.perf_counter()
                    im=read_image(path)
                    read_ms=(time.perf_counter()-start)*1000
                    r=solve(im,det,seg,missing_table_fallback=paper)
                    ms=(time.perf_counter()-start)*1000
                    assert not det.fastest_error,det.fastest_error
                    if k=='base':ref[i]=r
                    a,b=np.array(r['cells']),np.array(ref[i]['cells'])
                    delta=float(np.abs(a-b).max()) if a.shape==b.shape and a.size else None
                    records.append(dict(file=path.name,key=k,run=run,ms=ms,read_ms=read_ms,fast=r['routing']['decision']=='fastest_grid',
                        attempt=r['routing']['fastest_ms'],rows=r['row_count'],state=r['state'],delta=delta,
                        total_same=r.get('total_row')==ref[i].get('total_row')))
    (ROOT/'reports'/('grid_fht_wa.json' if small else 'grid_alternatives_wa.json')).write_text(json.dumps(records,indent=2))
    for k in methods:
        a=[r for r in records if r['key']==k]
        print(k,np.percentile(np.array([r['ms'] for r in a]).reshape(2,-1).mean(0),[50,95]).round(2),
              sum(r['fast'] for r in a),[r['delta'] for r in a[:4]],sum(r['total_same'] for r in a))
if __name__=='__main__':bench()


