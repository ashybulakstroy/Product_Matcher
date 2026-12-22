"""CPU table mask experiments. Run with tiny, fastest or fastest_hd."""
from benchmark_new_routes import ROOT,T,cv2,np,FastDetector,solve_routed,read_image,model,FairScanPaper,LongReceiptFallback
from fast_receipt_grid import _candidate
import time,sys,json,torch,subprocess,io
from pathlib import Path
from torch import nn
torch.set_num_threads(3)
torch.manual_seed(38)
cv2.setNumThreads(4)
key=sys.argv[1] if __name__=='__main__' else 'fastest'
assert key in ('tiny','fastest','fastest_hd')
stock=json.loads((T/'grid38_stock.json').read_text())
wa=[ROOT/'data/input'/f for f in stock['files']]
old=[json.loads(l) for l in (T/'grid38_installed85.jsonl').read_text().splitlines()]
cpu=FastDetector(allow_spinning=False)

def tensor(im):
    x=cv2.resize(im,(320,448) if key=='fastest_hd' else (160,224),interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(x).permute(2,0,1).float()/255

def prepare():
    cache=T/('grid38_teacher_hd.pt' if key=='fastest_hd' else 'grid38_teacher_v1.pt')
    if cache.exists():return torch.load(cache,weights_only=True)
    data=[]
    for a in old:
        im=read_image(Path(a['file']))
        tables=cpu.table(im)
        h,w=im.shape[:2]
        box=torch.tensor(tables[0]['xyxy'])/torch.tensor([w,h,w,h]) if len(tables)==1 else None
        data.append((tensor(im),box))
    torch.save(data,cache)
    return data

def features():
    if key=='tiny':
        return nn.Sequential(nn.Conv2d(1,8,5,2,2),nn.ReLU(),nn.Conv2d(8,16,3,2,1),nn.ReLU(),
            nn.Conv2d(16,24,3,2,1),nn.ReLU(),nn.Conv2d(24,24,3,1,1),nn.ReLU())
    repo=T/'fast38'
    if not (repo/'module/detector.py').exists():
        if not (repo/'.git').exists():
            subprocess.run(['git','clone','--no-checkout','https://github.com/dog-qiuqiu/FastestDet.git',str(repo)],check=True)
        subprocess.run(['git','-C',str(repo),'checkout','50473cd155cb088aa4a99e64ff6a4b3c24fa07e1','--','module'],check=True)
    sys.path.insert(0,str(repo))
    from module.detector import Detector
    net=Detector(80,True)
    raw=subprocess.check_output(['git','-C',str(repo),'show','50473cd155cb088aa4a99e64ff6a4b3c24fa07e1:weights/weight_AP05:0.253207_280-epoch.pth'])
    net.load_state_dict(torch.load(io.BytesIO(raw),map_location='cpu',weights_only=True))
    net.detect_head=nn.Identity()
    return net.eval().requires_grad_(False)

def train(data):
    x,y=map(torch.stack,zip(*data))
    enc=features()
    if key=='tiny':x=x.mean(1,keepdim=True)
    else:x=torch.cat([enc(z) for z in x.split(8)])
    head=nn.Sequential(nn.BatchNorm2d(x.shape[1] if key!='tiny' else 24),
        nn.Conv2d(x.shape[1] if key!='tiny' else 24,16,3,padding=1),nn.ReLU(),nn.Conv2d(16,1,1))
    net=nn.Sequential(enc,head) if key=='tiny' else head
    h,w=net(x[:2]).shape[-2:]
    v,u=torch.meshgrid((torch.arange(h)+.5)/h,(torch.arange(w)+.5)/w,indexing='ij')
    l,t,r,b=y[:,:,None,None].unbind(1)
    target=((u>=l)&(u<=r)&(v>=t)&(v<=b)).float()
    opt=torch.optim.Adam(net.parameters(),lr=.004)
    for step in range(150):
        idx=torch.randint(len(x),(12,))
        opt.zero_grad()
        loss=nn.functional.binary_cross_entropy_with_logits(net(x[idx])[:,0],target[idx])
        loss.backward()
        opt.step()
    print(key,len(x),loss.item(),flush=True)
    return nn.Sequential(enc,head).eval()

@torch.no_grad()
def locate(im):
    z=tensor(im)[None]
    if key=='tiny':z=z.mean(1,keepdim=True)
    mask=net(z)[0,0].numpy()
    if key=='fastest_hd':mask=cv2.resize(mask,(320,448))
    h,w=im.shape[:2]
    a=cv2.connectedComponentsWithStats((mask>0).astype('uint8'))[2][1:]
    if not len(a):return []
    x,y,u,v,_=max(a,key=lambda row:row[-1])
    return [dict(xyxy=(np.array([x,y,x+u,y+v])*[w,h,w,h]/([mask.shape[1],mask.shape[0]]*2)*1.).tolist(),score=1.)]

if __name__=='__main__':
    data=prepare()
def signature(x):
    a=x.mean(0).numpy()
    return cv2.resize(a,(24,32))
if __name__=='__main__':
    held=[signature(tensor(read_image(f))) for f in wa]
    trainset=[(x,y) for x,y in data if y is not None and min(np.abs(signature(x)-z).mean() for z in held)>.035]
    net=train(trainset)
    files=wa
    refs=stock['data']['fast/cpu'][:4]
    p=LongReceiptFallback(FairScanPaper());seg=model()
    rows=[]
    for j in range(2):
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
    k=key
    if rows:
     print('picodet',np.median([a['timing'].get('picodet',0) for a in refs]),'stock',np.median([a['ms'] for a in refs]))
     (ROOT/'reports'/f'{key}_wa.json').write_text(json.dumps([dict(zip('id ms search_ms fast same gap route old_rows rows file decision'.split(),r)) for r in rows],indent=2))
     (T/f'ys38_wa_{k}.json').write_text(json.dumps(rows))
     v=np.array([x[1] for x in rows]).reshape(-1,len(files)).mean(0)
     print(k,np.percentile(v,[0,50,95,100]).round(1),round(np.median([x[2] for x in rows]),1),sum(x[3] for x in rows),[x[0] for x in rows if not x[4]],round(max(x[5] or 0 for x in rows),2))
    
    
