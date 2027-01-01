"""Build masked digit prototypes and a CPU CNN from successful receipt crops."""
import argparse,base64,json,re
from pathlib import Path
import cv2,numpy as np,torch
from torch import nn
from App.ocr.thermal_digits import slots,predict,footer_slots,masked_rank,plain_digits


def verified_digits(folder):
    from .memory import load, record, crop
    from .collector import ROOT, controls, control_pixels, VERDICT
    held=controls(ROOT/'data/input')
    excluded=control_pixels(ROOT/'data/input')
    cells={}
    for path in sorted(folder.glob('*/'+VERDICT)):
        job=path.parent
        item=record(job,load(path),held)
        if not item or item['pixels'] in excluded:
            continue
        image=cv2.imdecode(np.fromfile(job/'original.png',np.uint8),1)
        with np.load(job/'grid_mesh.npz',allow_pickle=False) as mesh:
            grid,amount=mesh['cells'],mesh['amount']
        for sample in item['samples']:
            field=sample['field']
            points=amount if field=='total' else grid[sample['row'],sample['col']]
            patch=crop(image,points)
            text=re.sub(r'[TтТt₸\s]','',str(sample['text']))
            if field=='total':
                if not re.fullmatch(r'\d{3,}[.,]\d\d',text):
                    continue
                text=text[:-3][-3:]
                parts=footer_slots(patch)
            elif text.isdecimal():
                parts=slots(patch) if field in ('price','printed_total') else list(plain_digits(patch))
            else:
                continue
            key=(item['pixels'],sample['row'],field)
            if len(parts)!=len(text):
                continue
            manual=item['manual']
            if key in cells:
                old,prior,_=cells[key]
                if prior and not manual:
                    continue
                if prior==manual and old!=text:
                    cells[key]=(None,prior,[])
                    continue
            cells[key]=(text,manual,parts)
    for (pixels,_,_), (text,manual,parts) in cells.items():
        if not text:
            continue
        identity=int(pixels[:8],16)
        for d,(_,a) in zip(text,parts):
            if .06<(a>.45).mean()<.65:
                yield identity,int(d),a
                if manual and identity%5:
                    yield identity,int(d),a


def examples(data):
    for r in data:
        if r['status']!='match':continue
        for row in r['rows']:
            c=row['cells']['price']
            label=re.sub(r'[TтТt₸\s]','',c['text'])
            if not label.isdecimal() or (c.get('confidence') or 0)<.94:continue
            raw=r['crops'][str(row['row_id'])+'_price']
            im=cv2.imdecode(np.frombuffer(base64.b64decode(raw),np.uint8),0)
            cells=slots(im)
            if len(cells)!=len(label):continue
            for d,(_,a) in zip(label,cells):
                if .08<(a>.45).mean()<.65:
                    yield r['id'],int(d),a


def stress_test(samples,w):
    rng=np.random.default_rng(42)
    truth=[]; images=[]; ranks=[]
    for n,k,v in samples:
     center=rng.integers(4,16)
     a=cv2.warpAffine(v,np.float32([[1,.03,rng.uniform(-1,1)],[.01,1,rng.uniform(-1,1)]]),(20,26))
     a[:,center-3:center+4]=0
     a=cv2.GaussianBlur(a,(5,5),1.2)+rng.normal(0,.04,a.shape)
     images.append(a)
     truth.append(k)
     t=masked_rank(a,center,w['templates'])
     ranks.append(t[0] if t else -1)
    cnn=predict(np.array(images),w).argmax(1)
    ranks=np.array(ranks)
    print(len(truth),'cnn',sum(cnn==truth),'masked',sum(ranks==truth),'agree',sum(cnn==ranks),'agree right',sum((cnn==ranks)&(cnn==truth)))


def train_footer(samples, out):
    """Train a footer-only digit recognizer on pre-split, verified crops."""
    from App.ocr.thermal_digits import total_patches
    torch.manual_seed(38)
    torch.set_num_threads(4)
    rng = np.random.default_rng(38)
    groups = [[] for _ in range(10)]
    for text, image in samples:
        patches = total_patches(image)
        if patches is None or len(text) != len(patches):
            continue
        for digit, patch in zip(text, patches):
            groups[int(digit)].append(patch)
    if not all(groups):
        raise ValueError('Need all ten footer digits')
    model = nn.Sequential(nn.Flatten(), nn.Linear(520,64), nn.ReLU(), nn.Linear(64,10))
    opt = torch.optim.Adam(model.parameters(), lr=.003)
    for step in range(600):
        labels = rng.integers(0,10,80)
        x = torch.tensor(np.stack([groups[d][rng.integers(len(groups[d]))] for d in labels]))[:,None]
        affine = torch.eye(2,3).repeat(len(x),1,1) + torch.randn(len(x),2,3)*.045
        grid = nn.functional.affine_grid(affine,x.shape,align_corners=False)
        x = nn.functional.grid_sample(x,grid,align_corners=False)
        if step%3 == 0:
            x = nn.functional.avg_pool2d(x,3,1,1)
        loss = nn.functional.cross_entropy(model(x+torch.randn_like(x)*.04),torch.tensor(labels,dtype=torch.long))
        opt.zero_grad()
        loss.backward()
        opt.step()
    np.savez_compressed(out, **{k:v.detach().numpy() for k,v in model.state_dict().items()})


def train(source,out):
    torch.manual_seed(38)
    torch.set_num_threads(4)
    rng=np.random.default_rng(38)
    data=[] if source.is_dir() else json.loads(source.read_text(encoding='utf8'))
    samples=list(verified_digits(source) if source.is_dir() else examples(data))
    if not samples:
        raise ValueError('No usable verified digit samples')
    ids,y,x=map(np.array,zip(*samples))
    test=ids%5==0
    groups=[np.flatnonzero((y==d)&~test) for d in range(10)]
    print('train',len(set(ids[~test])),[len(g) for g in groups],'test',len(set(ids[test])),test.sum(),flush=True)
    if not all(len(g) for g in groups) or not test.any():raise ValueError('Need all ten classes and held out photos')
    templates=np.array([np.median(x[g],axis=0) for g in groups])
    net=nn.Sequential(nn.Conv2d(1,12,3),nn.ReLU(),nn.MaxPool2d(2),
                      nn.Conv2d(12,24,3),nn.ReLU(),nn.MaxPool2d(2),nn.Flatten(),nn.Linear(360,10))
    opt=torch.optim.Adam(net.parameters(),lr=.003)
    for step in range(420):
        labels=rng.integers(0,10,96)
        batch=torch.tensor(x[[rng.choice(groups[d]) for d in labels]])[:,None]
        affine=torch.eye(2,3).repeat(len(batch),1,1)+torch.randn(len(batch),2,3)*.045
        affine[:,0,2]*=2
        batch=nn.functional.grid_sample(batch,nn.functional.affine_grid(affine,batch.shape,align_corners=False),align_corners=False)
        gap=torch.randint(-3,22,(len(batch),1,1,1))
        batch*=((torch.arange(20)-gap).abs()>torch.randint(0,5,gap.shape))
        if step%2:batch=nn.functional.avg_pool2d(batch,3,1,1)
        logits=net(batch+torch.randn_like(batch)*.045)
        loss=nn.functional.cross_entropy(logits,torch.tensor(labels,dtype=torch.long))
        opt.zero_grad()
        loss.backward()
        opt.step()
    weights={k:v.detach().numpy() for k,v in net.state_dict().items()}
    np.testing.assert_allclose(predict(x[test],weights),net(torch.tensor(x[test])[:,None]).softmax(1).detach().numpy(),atol=1e-5)
    bold=[[] for _ in range(10)]
    for r in data:
        if r['id'] not in ids[~test]:continue
        text=re.sub(r'\s+','',r['total'])
        m=re.fullmatch(r'(\d{3,})[.,]\d\d[тТtT₸]?',text)
        if not m:continue
        im=cv2.imdecode(np.frombuffer(base64.b64decode(r['crops']['0_total']),np.uint8),0)
        for d,(_,a) in zip(m[1][-3:],footer_slots(im)):bold[int(d)].append(a)
    print('footer samples',list(map(len,bold)))
    footer=np.array([np.median(group,axis=0) if group else templates[d] for d,group in enumerate(bold)])
    if source.is_dir():
        from App.ocr.thermal_digits import load_weights
        active=load_weights()
        footer=active['footer']
        for label,params in [('existing',active),('candidate',weights)]:
            guess=predict(x[test],params).argmax(1)
            print(label,'held-out digits',int((guess==y[test]).sum()),'/',len(guess))
    np.savez_compressed(out,templates=templates,footer=footer,train_ids=np.unique(ids[~test]),**weights)
    stress_test([s for s in samples if s[0]%5==0],dict(weights,templates=templates))
    for w in [0,5,7]:
        a=x[test].copy()
        if w:a*=np.abs(np.arange(20)-rng.integers(3,17,(len(a),1,1)))>w//2
        print('gap',w,'accuracy',np.mean(predict(a,weights).argmax(1)==y[test]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    if args.out.with_suffix('.npz').resolve()==(Path(__file__).resolve().parents[1]/'ocr/thermal_weights.npz'):
        parser.error('Use a separate candidate file')
    train(args.source,args.out)


if __name__ == "__main__":
    main()
