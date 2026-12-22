"""Paired WhatsApp experiment. Optional --export builds smaller input graphs."""
from batch_receipt_grid import ROOT, read_image, grid_runner, cv2, np, model, LongReceiptFallback, FairScanPaper
import fastest_grid as fg
from pathlib import Path
import time,json,os,sys
T=Path(os.environ['TEMP'])
original=fg.rails
cv2.setNumThreads(4)

def run():
    files=sorted((ROOT/'data/input').glob('WhatsApp*.jpeg'))
    assert len(files)==4
    seg=model()
    paper=LongReceiptFallback(FairScanPaper())
    rows=[]
    with grid_runner() as (solve,det):
        standard=det.fastest
        nets={w:fg.FastestGrid(T/f'fast38_{w}.onnx') for w in (128,96)}
        nets[160]=standard
        keys=['base','128','96','no_retry','expanded','gray','pre320','pre416']
        half='--half' in sys.argv
        if half:keys=['base','half','half_gray']
        class Variant:
            def solve(self,im):
                h,w=im.shape[:2]
                t=time.perf_counter()
                net=nets[int(key) if key.isdigit() else 160]
                _,_,hh,ww=net.session.get_inputs()[0].shape
                src=im
                if key.startswith('pre'):
                    factor=int(key[3:])/max(w,h)
                    src=cv2.resize(im,None,fx=factor,fy=factor,interpolation=cv2.INTER_AREA)
                x=np.ascontiguousarray(cv2.resize(src,(ww,hh)).transpose(2,0,1)[None],dtype=np.float32)/255
                z=net.session.run(['bounds'],{'image':x})[0]
                info['detect']=1000*(time.perf_counter()-t)
                return fg.improved(im,z*[w,h,w,h])
        def rails(im,box,*,expanded=False):
            if expanded and key in ('no_retry','expanded'):return None
            wide=expanded or key=='expanded'
            info['wide']+=int(wide)
            t=time.perf_counter()
            e=original(im,box,expanded=wide)
            info['rails']+=1000*(time.perf_counter()-t)
            return e
        blank=np.zeros((600,400,3),np.uint8)
        det.table(blank)
        det.fastest=Variant()
        fg.rails=rails
        for key in ('base','128','96'):
            info=dict(wide=0,rails=0)
            det.fastest.solve(blank)
        for j in range(2):
            for i,f in enumerate(files):
                pair={}
                order=keys[i:]+keys[:i]
                for key in order[::-1] if j else order:
                    info=dict(wide=0,rails=0)
                    start=time.perf_counter()
                    if key.startswith('half'):
                        im=cv2.imdecode(np.fromfile(f,np.uint8),cv2.IMREAD_REDUCED_COLOR_2 if key=='half' else cv2.IMREAD_REDUCED_GRAYSCALE_2)
                        if im.ndim==2:im=cv2.cvtColor(im,cv2.COLOR_GRAY2BGR)
                    else:im=cv2.cvtColor(cv2.imdecode(np.fromfile(f,np.uint8),0),cv2.COLOR_GRAY2BGR) if key=='gray' else read_image(f)
                    info['read']=1000*(time.perf_counter()-start)
                    r=solve(im,det,seg,begin=start,missing_table_fallback=paper)
                    ms=1000*(time.perf_counter()-start)
                    assert not det.fastest_error,det.fastest_error
                    if key.startswith('half'):
                        for obj,field in [(r,'cells'),(r['total_row'],'amount'),(r['total_row'],'label_region')]:
                            if obj.get(field):obj[field]=(np.array(obj[field])*2+.5).tolist()
                    pair[key]=(r,dict(info,key=key,file=f.name,run=j,ms=ms,fast=r['routing']['decision']=='fastest_grid'))
                ref=pair['base'][0]
                for key,(r,a) in pair.items():
                    same=all(r.get(k)==ref.get(k) for k in ('state','row_count','columns')) and r['total_row']['state']==ref['total_row']['state']
                    gap=float(np.linalg.norm(np.array(ref['cells'])-r['cells'],axis=-1).max()) if same else None
                    if same and ref['total_row'].get('amount'):
                        a['amount_gap']=float(np.linalg.norm(np.array([np.array(ref['total_row']['amount']).min(0),np.array(ref['total_row']['amount']).max(0)])-np.array([np.array(r['total_row']['amount']).min(0),np.array(r['total_row']['amount']).max(0)]),axis=-1).max())
                    rows.append(dict(a,same=same,gap=gap,exact=r['cells']==ref['cells'] and r['total_row']==ref['total_row']))
        fg.rails=original
    (ROOT/'reports'/('whatsapp_half.json' if half else 'whatsapp_hypotheses.json')).write_text(json.dumps(rows,indent=2))
    for k in keys:
        a=[r for r in rows if r['key']==k]
        v=np.array([r['ms'] for r in a]).reshape(2,4).mean(0)
        print(k,np.percentile(v,[50,95]).round(2),*[round(np.median([r[m] for r in a]),2) for m in ('read','detect','rails')],*[sum(r[m] for r in a) for m in ('fast','wide','same','exact')],round(max(r['gap'] or 0 for r in a),2))
if __name__=='__main__':
    if '--export' in sys.argv:
        from export_fastest_grid import Bounds,torch,nn
        m=Bounds(-1).eval()
        m.net[1][3]=nn.Sequential(nn.Upsample(size=(14,10),mode='bilinear',align_corners=False),nn.Flatten())
        for w,h in [(128,192),(96,128)]:
            torch.onnx.export(m,torch.rand(1,3,h,w),str(T/f'fast38_{w}.onnx'),opset_version=17,dynamo=False,input_names=['image'],output_names=['bounds'])
    run()
