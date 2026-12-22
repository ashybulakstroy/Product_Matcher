from benchmark_outer import (ROOT,T,old,wa,detector,rails,cv2,np,time,json,read_image,cpu,
    model,LongReceiptFallback,FairScanPaper,solve_routed)
from fast_receipt_grid import _candidate,pipeline
from benchmark_student import stock
from collections import Counter
import sys

def improved(im,box,repair=False):
    e=rails(im,box)
    if e is None and repair:e=rails(im,box,expanded=True)
    if e is None:return None,'no_rails'
    audit={'start':time.perf_counter()}
    tables=[dict(xyxy=e.tolist(),score=1.)]
    roi,_=pipeline.area_for_table(im,tables[0])
    l,t,r,b=roi
    w=e[2]-e[0]
    # Remove only the side margins beyond the confirmed outer rails.
    result=_candidate(im,tables,audit,rail_bounds=(e[0]-l-.012*w,e[2]-l+.012*w))
    if result:
        pts=np.array(result['cells']).reshape(-1,2)
        limits=np.array([pts[:,1].min(),pts[:,1].max()])
        pitch=(limits[1]-limits[0])/result['row_count']
        if max(abs(limits-e[[1,3]]))>.55*pitch:return None,'end_rows'
    if not result and repair:
        from repair_vertical import repair as recover
        result=recover(im,e,audit['decision']=='broken_rows')
        if result:return result,'repair'
    return result,audit['decision']

def run(full,probe=False):
    enhanced="repair" in sys.argv
    rows=[]
    if not probe:
        seg=model()
        paper=LongReceiptFallback(FairScanPaper())
    if enhanced and not probe:from repair_vertical import repair
    for g in ([0,1,2] if full else [-1]):
        predict=detector(g)
        predict(np.zeros((640,480,3),np.uint8))
        for j in range(1 if full else 2):
            for i in (range(g,len(old),3) if full else range(4)):
                f=ROOT/old[i]['file'] if full else wa[i]
                a=old[i]['cpu'] if full else stock['data']['fast/cpu'][i]
                keys=['cpu','margin','new'] if enhanced else ['cpu','new']
                offset=(i+j)%len(keys)
                for key in (['new'] if probe else keys[offset:]+keys[:offset]):
                    start=time.perf_counter()
                    im=read_image(f)
                    res,why=improved(im,predict(im),enhanced and key=='new') if key!='cpu' else (None,'stock')
                    fast=res is not None
                    if not fast and not probe:res=solve_routed(im,cpu,seg,missing_table_fallback=paper)
                    ms=1000*(time.perf_counter()-start)
                    gap=end=same=None
                    if res:
                        same=(a['state'],a['rows'],a['cols'],a['total']['state'])==(res['state'],res.get('row_count'),res.get('columns'),res['total_row']['state'])
                        if same and a['cells']:
                            d=np.linalg.norm(np.array(a['cells'])-res['cells'],axis=-1)
                            gap=float(d.max())
                            end=float(max(d[:4].max(),d[-4:].max()))
                    rows.append(dict(id=i+1,run=j,key=key,fast=fast,ms=ms,decision=why,same=same,gap=gap,end=end,ref=a['rows'],actual=res and res.get('row_count')))
    for key in ['new','cpu','margin']:
        a=[r for r in rows if r['key']==key]
        if not a:continue
        v=np.array([r['ms'] for r in a]).reshape(1 if full else 2,-1).mean(0)
        print(key,np.percentile(v,[0,50,95,100]).round(1),Counter(r['decision'] for r in a),
              [(r['id'],r['ref'],r['actual'],r['gap']) for r in a if r['same']==False or (r['gap'] or 0)>4],max(r['end'] or 0 for r in a))
    dest='margin_full' if full else 'margin_wa'
    if enhanced:dest=dest.replace('margin','repair')
    ((T/'margin_probe.json') if probe else ROOT/'reports'/(dest+'.json')).write_text(json.dumps(rows,indent=2))

if __name__=='__main__':
    run('full' in sys.argv,'probe' in sys.argv)

