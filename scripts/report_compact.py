from batch_receipt_grid import ROOT,read_image,cv2,np
from pathlib import Path
import base64,json,os
reports=ROOT/'reports'
doc=['<!doctype html><meta charset=utf-8><title>U-Net · 101 и 157</title><style>body{font:17px system-ui;max-width:1100px;margin:auto}section{display:flex;gap:20px}article{flex:1}img{width:100%}</style>']
for i in [101,157]:
 doc.append(f'<h2>Чек №{i}</h2><section>')
 for file,title in [('optimized158','До оптимизации'),('compact158','Два фрагмента U-Net')]:
  r=next(x for x in json.loads((reports/(file+'.json')).read_text()) if x['id']==i)
  im=read_image(Path(r['files'][0]))
  for c in r['cells']:cv2.polylines(im,[np.rint(c).astype('int32')],True,(255,50,0),1,cv2.LINE_AA)
  if r['total_row'].get('amount'):cv2.polylines(im,[np.rint(r['total_row']['amount']).astype('int32')],True,(0,150,0),1)
  x,y,u,v=r['roi']
  pic=im[y:v,x:u]
  if file=='compact158':
   cv2.imwrite(str(Path(os.environ['TEMP'])/f'final{i}.png'),pic)
   print(i,r['row_count'],r['retry_method'],r['tile_count'])
  legend='Синие линии — границы ячеек, зелёная рамка — сумма. Общие границы могут перекрываться.' if r['cells'] else 'Подтверждённой сетки нет.'
  if not r['cells']:
   legend='?????? ??????. ?????? U-Net 768 ?? ???? ?????????? ???? ?? ?????????? ?????.'
  if r.get('retry_method')=='two_tiles_clahe':
   legend='???????? ????????? CLAHE. '+legend
  doc.append(f'<article><h3>{title} · {r["ms"]} мс</h3><p>{r["model_resolution"]} · {r["tile_count"]} фр. · {legend}</p><img src="data:image/png;base64,'+base64.b64encode(cv2.imencode('.png',pic)[1]).decode()+'"></article>')
 doc.append('</section>')
(reports/'compact_review.html').write_text(''.join(doc),encoding='utf8')
