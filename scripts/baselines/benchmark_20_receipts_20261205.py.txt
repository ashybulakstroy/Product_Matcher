import json, os, time, statistics, base64, html
from pathlib import Path
import cv2, numpy as np, onnxruntime as ort
R=Path(__file__).resolve().parent.parent; T=Path(os.environ['TEMP'])/'grid20'; T.mkdir(exist_ok=True)
items=json.loads((R/'data/dataset_inventory.json').read_text(encoding='utf8'))['images']
indices=[0,1,2,3,4,5,6,8,10,12,13,15,16,18,21,39,28,31,32,38]
models=[('PicoDet-S_layout_3cls','picodet-s_layout_3cls.onnx',480,480,1),('PicoDet_layout_1x_table','picodet_layout_1x_table.onnx',800,608,0)]
opts=ort.SessionOptions(); opts.intra_op_num_threads=4; opts.log_severity_level=3
sessions={n:ort.InferenceSession(str(R/'models'/f),opts,providers=['CPUExecutionProvider']) for n,f,_,_,_ in models}
mean=np.array([.485,.456,.406],np.float32);std=np.array([.229,.224,.225],np.float32)
res=[]
for idx in indices:
 x=items[idx]; im=cv2.imdecode(np.fromfile(str(R/x['path']),np.uint8),1); h,w=im.shape[:2]; row={'index':idx,'path':x['path'],'sha256':x['sha256'],'size':[w,h],'models':{}}
 for name,filename,ih,iw,cls in models:
  sess=sessions[name]
  def run():
   t=time.perf_counter(); rgb=cv2.cvtColor(im,cv2.COLOR_BGR2RGB); pic=cv2.resize(rgb,(iw,ih),interpolation=cv2.INTER_CUBIC); a=(pic.astype(np.float32)/255-mean)/std; chw=np.ascontiguousarray(a.transpose(2,0,1)[None]); sf=np.array([[ih/h,iw/w]],np.float32); pred,count=sess.run(None,{'image':chw,'scale_factor':sf}); raw=np.asarray(pred)[:int(count[0])]; boxes=[{'score':float(v[1]),'xyxy':[float(q) for q in v[2:6]]} for v in raw if int(v[0])==cls and v[1]>=.5]; return boxes,(time.perf_counter()-t)*1000
  run(); times=[]
  for _ in range(3): boxes,ms=run(); times.append(ms)
  row['models'][name]={'boxes':boxes,'ms':statistics.median(times),'times_ms':times}; out=im.copy()
  for b in boxes:
   p=np.rint(b['xyxy']).astype(int); cv2.rectangle(out,tuple(p[:2]),tuple(p[2:]),(0,0,255),max(3,w//250))
  cv2.imencode('.jpg',out,[cv2.IMWRITE_JPEG_QUALITY,85])[1].tofile(str(T/f'{idx}_{models.index((name,filename,ih,iw,cls))}.jpg'))
 res.append(row); print(idx,[(k,len(v['boxes']),round(v['ms'])) for k,v in row['models'].items()],flush=True)
(R/'reports/проверка_20_чеков_данные.json').write_text(json.dumps(res,ensure_ascii=False,indent=2),encoding='utf8')

