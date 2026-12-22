import base64,json,os
from pathlib import Path
from benchmark_direct_long import main,ROOT,np
from batch_receipt_grid import cv2

items=[]
def collect(idx,im,ref,pair):
    log,new=pair
    assert log['accepted']
    a,b=[np.array(r['cells']) for r in (ref,new)]
    c,k,d=np.unravel_index(abs(a-b).argmax(),a.shape)
    x,y=np.rint((a[c,k]+b[c,k])/2).astype(int)
    print(idx,c//4+1,c%4+1,k,a[c,k],b[c,k],float(abs(a-b).max()))
    crop=im[y-64:y+64,x-110:x+110]
    cv2.imwrite(str(Path(os.environ['TEMP'])/f'detail{idx}.png'),cv2.resize(crop,None,fx=3,fy=3))
    items.append(dict(id=idx,rows=log['rows'],size=log['resolution'],row=int(c//4+1),col=int(c%4+1),
                      delta=float(abs(a-b).max()),axis='XY'[d],x=int(x),y=int(y),a=a.tolist(),b=b.tolist(),
                      p=a[c,k].tolist(),q=b[c,k].tolist(),
                      photo=base64.b64encode(cv2.imencode('.png',im)[1]).decode()))
main(True,collect)
items.sort(key=lambda r:-r['delta'])
out=ROOT/'reports/long_boundary_comparison.html'
out.write_text('<!doctype html><meta charset=utf-8><script>const data='+json.dumps(items)+'</script>'+Path(__file__).with_suffix('.html').read_text(encoding='utf-8'),encoding='utf-8')

