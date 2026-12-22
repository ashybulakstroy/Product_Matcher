"""Three-fold held-out comparison with shared production fallback."""
import benchmark_student as s
from benchmark_student import T,ROOT,old,prepare,signature,torch,np,cv2,time,json,model,read_image,LongReceiptFallback,FairScanPaper
from benchmark_regression import train
from fastest_grid import improved, FastestGrid
from long_receipt_grid import grid_runner
from collections import Counter

class Student:
    def __init__(self,detect):
        self.detect=detect
    def solve(self,image):
        tables=self.detect(image)
        if not tables:return None,'empty'
        return improved(image,np.asarray(tables[0]['xyxy']))

def main():
    data=prepare()
    assert len(data)==len(old)==85
    sig=np.stack([signature(x) for x,y in data])
    seg=model()
    paper=LongReceiptFallback(FairScanPaper())
    rows=[]
    s.key='tiny'
    with grid_runner(fastest=False) as (solve,det):
        blank=np.zeros((640,480,3),np.uint8)
        det.table(blank)
        for g in range(3):
            test=np.arange(g,85,3)
            examples=[(x,y) for k,(x,y) in enumerate(data) if y is not None and
                      np.abs(sig[test]-sig[k]).mean((1,2)).min()>.035]
            torch.manual_seed(38)
            s.net=s.train(examples)
            soft=train('soft',*map(torch.stack,zip(*examples)))
            nets={'CNN':Student(s.locate),'Soft':Student(soft),'FastestDet':FastestGrid(T/f'grid_fold_{g}.onnx')}
            for net in nets.values():net.solve(blank)
            for i in map(int,test):
                f=ROOT/old[i]['file']
                a=old[i]['cpu']
                keys=list(nets)
                k=(i//3+g)%3
                for key in keys[k:]+keys[:k]:
                    det.fastest=nets[key]
                    t=time.perf_counter()
                    im=read_image(f)
                    r=solve(im,det,seg,begin=t,missing_table_fallback=paper)
                    ms=(time.perf_counter()-t)*1000
                    assert not det.fastest_error,det.fastest_error
                    audit=r['routing']
                    same=(a['state'],a['rows'],a['cols'],a['total']['state'])==(r['state'],r.get('row_count'),r.get('columns'),r['total_row']['state'])
                    gap=end=None
                    if same and a['cells']:
                        d=np.linalg.norm(np.array(a['cells'])-r['cells'],axis=-1)
                        gap=float(d.max())
                        end=float(max(d[:4].max(),d[-4:].max()))
                    rows.append(dict(id=i+1,fold=g,train=len(examples),key=key,ms=ms,attempt=audit['fastest_ms'],
                        fast=audit['decision']=='fastest_grid',why=audit['fastest_decision'],backend=det.backend,
                        route=r['route'],same=same,gap=gap,end=end,ref=a['rows'],actual=r.get('row_count'),total=r['total_row']['state']))
                    (T/f'grid38_check_{key}_{i}.json').write_text(json.dumps(dict(cells=r['cells'],total=r['total_row'])))
            print('fold',g,flush=True)
            (ROOT/'reports/student_grid85.json').write_text(json.dumps(rows,indent=2))
    for key in nets:
        a=[r for r in rows if r['key']==key]
        print(key,np.percentile([r['ms'] for r in a],[0,50,95,100]).round(1),sum(r['fast'] for r in a),Counter(r['why'] for r in a),
              [r['id'] for r in a if not r['same']],max(r['gap'] or 0 for r in a))
if __name__=='__main__':main()
