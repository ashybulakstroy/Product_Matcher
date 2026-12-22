"""Compare direct regression, soft boundary distillation and full FastestDet tuning."""
from benchmark_student import (torch,nn,cv2,np,wa,ROOT,T,read_image,cpu,prepare,signature,
    features,tensor,model,LongReceiptFallback,FairScanPaper,solve_routed,_candidate,time,json)
from torchvision.models import mobilenet_v3_small
import torch.nn.functional as F

torch.hub.set_dir(str(T/'torch38/hub'))
torch.set_num_threads(3)
def train(key,X,Y,save=None):
    torch.manual_seed(38)
    if key=='mobile':
        enc=mobilenet_v3_small(weights='DEFAULT').features[:9]
    elif key=='fast':
        enc=features().requires_grad_(True)
    else:
        layers=[]
        c=3
        for d in [12,24,32,48]:
            layers.extend([nn.Conv2d(c,d,3,2,1),nn.BatchNorm2d(d),nn.SiLU()])
            c=d
        enc=nn.Sequential(*layers)
    def prep(x):
        return (x.flip(1)-.45)/.225 if key=='mobile' else x
    c=enc.eval()(prep(X[:2])).size(1)
    head=nn.Sequential(nn.Conv2d(c,12,1),nn.BatchNorm2d(12),nn.SiLU(),
                       nn.Flatten(),nn.Linear(12*14*10,4 if key=='mobile' else 256))
    net=nn.Sequential(enc,head)
    opt=torch.optim.AdamW([dict(params=enc.parameters(),lr=.002 if key=='soft' else .00025),
                           dict(params=head.parameters(),lr=.001)])
    bins=(torch.arange(64)+.5)/64
    def predict(z):
        return Y.mean(0)+z*.1 if key=='mobile' else (z.view(-1,4,64).softmax(-1)*bins).sum(-1)
    for step in range(100):
        idx=torch.randint(len(X),(8,))
        xy=(torch.rand(8,2)-.5)*.08
        grid=F.affine_grid(torch.eye(2,3).repeat(8,1,1),X[idx].shape,align_corners=False)
        x=F.grid_sample(X[idx],grid-2*xy[:,None,None],padding_mode='border',align_corners=False)
        y=(Y[idx]+xy.repeat(1,2)).clamp(0,1)
        z=net(prep(x))
        loss=F.smooth_l1_loss(predict(z),y,beta=.025)*10
        if key!='mobile':
            target=(-.5*((y[:,:,None]-bins)/.025)**2).softmax(-1)
            loss=loss-(target*z.view(-1,4,64).log_softmax(-1)).sum(-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    if save is not None:torch.save(net.state_dict(),save)
    net.eval()
    print(key,'loss',loss.item(),flush=True)
    @torch.no_grad()
    def detect(im):
        h,w=im.shape[:2]
        box=predict(net(prep(tensor(im)[None])))[0].clamp(0,1).numpy()*[w,h,w,h]
        return [dict(xyxy=box.tolist(),score=1.)]
    return detect

if __name__=="__main__":
    held=[signature(tensor(read_image(f))) for f in wa]
    samples=[(x,y) for x,y in prepare() if y is not None and
             min(np.abs(signature(x)-z).mean() for z in held)>.035]
    X,Y=map(torch.stack,zip(*samples))
    print('training',len(X),flush=True)
    
    seg=model()
    paper=LongReceiptFallback(FairScanPaper())
    def stock(im):
        return solve_routed(im,cpu,seg,missing_table_fallback=paper)
    
    
    import sys
    from benchmark_student import old
    if 'full' in sys.argv:
        data=prepare()
        sig=np.stack([signature(x) for x,y in data])
        out=[]
        for fold in range(3):
            test=np.arange(fold,len(old),3)
            samples=[(x,y) for k,(x,y) in enumerate(data) if y is not None and
                     np.abs(sig[test]-sig[k]).mean((1,2)).min()>.035]
            X,Y=map(torch.stack,zip(*samples))
            detect=train('fast',X,Y)
            for i in test:
                a=old[i]['cpu']
                f=ROOT/old[i]['file']
                t=time.perf_counter()
                im=read_image(f)
                start=time.perf_counter()
                boxes=detect(im)
                dt=1000*(time.perf_counter()-start)
                audit={'start':start}
                r=_candidate(im,boxes,audit)
                fast=r is not None
                if not fast:r=stock(im)
                ms=1000*(time.perf_counter()-t)
                same=(a['state'],a['rows'],a['cols'],a['total']['state'])==(r['state'],r.get('row_count'),r.get('columns'),r['total_row']['state'])
                gap=float(np.linalg.norm(np.array(a['cells'])-r['cells'],axis=-1).max()) if same and a['cells'] else None
                out.append(dict(id=int(i+1),file=f.parent.name,train=len(X),ms=ms,search=dt,fast=fast,
                                decision=audit['decision'],same=same,gap=gap,rows=r.get('row_count'),ref=a['rows'],stock=a['ms']))
            print(fold,len(out),flush=True)
            (ROOT/'reports/regression_full.json').write_text(json.dumps(out,indent=2))
        sys.exit()
    
    models={'cpu':cpu.table}
    for key in ['mobile','soft','fast']:
        models[key]=train(key,X,Y)
    
    blank=np.zeros((900,600,3),np.uint8)
    for detect in models.values():
        detect(blank)
    rows=[]
    for j in range(2):
        for i,f in enumerate(wa):
            order=list(models)
            if j:order.reverse()
            for key in order:
                t=time.perf_counter()
                im=read_image(f)
                start=time.perf_counter()
                tables=models[key](im)
                dt=1000*(time.perf_counter()-start)
                audit={'start':start}
                r=_candidate(im,tables,audit) if key!='cpu' else None
                fast=r is not None
                if key=='cpu':
                    class Cached:
                        def table(self,image):
                            return tables if image is im else cpu.table(image)
                    r=solve_routed(im,Cached(),seg,missing_table_fallback=paper)
                elif not fast:
                    r=stock(im)
                ms=1000*(time.perf_counter()-t)
                rows.append(dict(key=key,file=f.name,run=j,ms=ms,search=dt,fast=fast,
                    decision=audit.get('decision',r['route']),box=tables[0]['xyxy'] if tables else None,
                    structure=[r['state'],r.get('row_count'),r.get('columns'),r['total_row']['state']],
                    cells=r['cells']))
    for row in rows:
        ref=next(a for a in rows if a['key']=='cpu' and a['file']==row['file'] and a['run']==row['run'])
        row['same']=row['structure']==ref['structure']
        if row['same'] and ref['cells']:
            row['gap']=float(np.linalg.norm(np.array(row['cells'])-ref['cells'],axis=-1).max())
        if row['box'] and ref['box']:
            row['error_px']=np.abs(np.array(row['box'])-ref['box']).tolist()
    for key in models:
        a=[r for r in rows if r['key']==key]
        v=np.array([r['ms'] for r in a]).reshape(2,4).mean(0)
        print(key,np.percentile(v,[0,50,95,100]).round(1),np.median([r['search'] for r in a]),
              [r['decision'] for r in a[:4]],sum(r['same'] for r in a),max(r.get('gap',0) for r in a),
              np.median([r['error_px'] for r in a],0).round(1))
    for row in rows:del row['cells']
    (ROOT/'reports/regression_wa.json').write_text(json.dumps(rows,indent=2))
