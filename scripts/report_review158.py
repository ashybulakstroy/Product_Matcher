import base64,json
from pathlib import Path
from batch_receipt_grid import ROOT,cv2,np,read_image
reports=ROOT/'reports'
data=json.loads((reports/'optimized158.json').read_text())
html=['<!doctype html><meta charset=utf-8><title>Проверка сеток</title><style>body{font:17px system-ui;max-width:900px;margin:auto}img{max-width:100%;max-height:850px}article{border-bottom:2px solid #ddd;padding:16px}</style><h1>Проверка сложных чеков</h1>']
for r in data:
 if r['state']=='candidate_supported' and not r['diff']:continue
 im=read_image(Path(r['files'][0]))
 partial=r.get('partial_grid') or {}
 for j,cell in enumerate(r['cells'] or partial.get('cells',[])):
  color=(0,110,255) if j in partial.get('estimated_cell_indices',[]) else (255,90,0)
  cv2.polylines(im,[np.rint(cell).astype('int32')],True,color,2,cv2.LINE_AA)
 total=(r.get('total_row') or {}).get('amount')
 if total:cv2.polylines(im,[np.rint(total).astype('int32')],True,(50,160,0),2)
 if r['id']==146:
  im=cv2.rotate(im,cv2.ROTATE_90_CLOCKWISE)
  cv2.imwrite('R:/Temp/approved146.png',im[470:1050,90:820])
 title='Частичная реконструкция' if partial else {'candidate_supported':'Сетка прошла проверки','visible_part_only':'Край кадра','not_confident':'Нет подтверждённой сетки'}[r['state']]
 method='FastestDet с поворотом' if r['id']==146 else r['route']
 legend='Синий — границы ячеек. Оранжевый — достроенные ячейки. Зелёный — сумма. Общие линии могут перекрываться.' if r['cells'] or partial else 'Исходное фото без разметки.'
 html.append(f'<article><h2>№{r["id"]} · {title}</h2><p>{method} · {r["before"]:.1f} → {r["ms"]:.1f} мс</p><p>{legend}</p><img src="data:image/jpeg;base64,'+base64.b64encode(cv2.imencode('.jpg',im)[1]).decode()+'"></article>')
(reports/'review158.html').write_text(''.join(html),encoding='utf8')
