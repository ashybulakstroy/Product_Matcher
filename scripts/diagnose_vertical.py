from benchmark_outer import *
from fast_receipt_grid import pipeline,_candidate,_spans,_strokes
from collections import Counter
prev={r['id']:r for r in json.loads((ROOT/'reports/outer_full.json').read_text()) if r['key']=='adaptive'}
def diagnose(im,box,a):
    e=rails(im,box)
    roi,_=pipeline.area_for_table(im,dict(xyxy=box if e is None else e))
    x,y,u,v=roi
    gray=cv2.resize(cv2.cvtColor(im[y:v,x:u],cv2.COLOR_BGR2GRAY),(600,round(600*(v-y)/(u-x))))
    ink=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,15,5)
    ink[:,:12]=ink[:,-12:]=0
    lengths=_spans(_strokes(ink.T.copy()))
    longest=max(lengths,default=0)
    count=sum(s>=.71*longest for s in lengths)
    pts=np.array(a['cells']).reshape(-1,2)
    clip=[]
    oracle='no_grid'
    if len(pts):
        bounds=np.r_[pts.min(0),pts.max(0)]
        clip=[k for k,d in zip('LTRB',(bounds-roi)*[1,1,-1,-1]) if d<0]
        audit={'start':time.perf_counter()}
        _candidate(im,[dict(xyxy=bounds.tolist(),score=1.)],audit)
        oracle=audit['decision']
    return dict(confirmed=e is not None,clip=clip,count=count,coverage=round(longest/len(gray),2),oracle=oracle,rows=a['rows'])

if __name__=='__main__':
    out=[]
    for g in range(3):
        predict=detector(g)
        for i in range(g,len(old),3):
            if prev[i+1]['decision']!='vertical_profile':continue
            im=read_image(ROOT/old[i]['file'])
            out.append(dict(id=i+1,**diagnose(im,predict(im),old[i]['cpu'])))
    (ROOT/'reports/vertical_diagnosis.json').write_text(json.dumps(out,indent=2))
    for k in ['confirmed','count','oracle','clip']:print(k,Counter(str(r[k]) for r in out))
    print([(r['id'],r['rows'],r['count'],r['coverage']) for r in out])

