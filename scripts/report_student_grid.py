from pathlib import Path
import os,json,cv2,numpy as np,base64
T=Path(os.environ['TEMP'])
old=[json.loads(l) for l in (T/'grid38_installed85.jsonl').read_text().splitlines()]
rows=json.load(open('reports/student_grid85.json'))
names={'CNN':'CNN','Soft':'Дистилляция','FastestDet':'FastestDet'}
sets={k:{r['id'] for r in rows if r['key']==k and r['fast']} for k in names}
page='<meta charset=utf-8><style>body{font:16px system-ui;margin:2em}section{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}img{width:100%}small{display:block;margin:8px 0}</style><h1>85 чеков · проверка сеток</h1><p>Три группы с исключением проверочных снимков из обучения. Время включает чтение и резерв. Если сработал резерв, показана его сетка. Клик по номеру открывает сравнение.</p>'
for k in names:
 a=[r for r in rows if r['key']==k]
 print(k,sets[k]-sets['FastestDet'],np.median([r['ms'] for r in a if r['fast']]),max(r['end'] or 0 for r in a),set(r['backend'] for r in a))
 page+=f"<p>{names[k]} · самостоятельно {len(sets[k])}/85 · медиана {np.median([r['ms'] for r in a]):.1f} мс</p>"
for i,item in enumerate(old):
 im=cv2.imdecode(np.fromfile(item['file'],np.uint8),1)
 page+=f'<details><summary>Чек №{i+1} · '+', '.join(names[k] for k in names if i+1 in sets[k])+'</summary><section>'
 for k,name in names.items():
  a=next(r for r in rows if r['id']==i+1 and r['key']==k)
  r=json.loads((T/f'grid38_check_{k}_{i}.json').read_text())
  img=im.copy()
  if r['cells']:
   cv2.polylines(img,np.rint(item['cpu']['cells']).astype(np.int32),True,(245,80,10),4)
   cv2.polylines(img,np.rint(r['cells']).astype(np.int32),True,(0,210,0),2)
  if r['total'].get('amount'):cv2.polylines(img,[np.rint(r['total']['amount']).astype(np.int32)],True,(160,0,255),2)
  img=cv2.resize(img,(520,round(520*len(img)/img.shape[1])),interpolation=cv2.INTER_AREA)
  src=base64.b64encode(cv2.imencode('.jpg',img,[1,82])[1]).decode()
  mode='самостоятельно' if a['fast'] else 'резерв '+a['route']
  page+=f"""<article><b>{name} · {mode} · {a['ms']:.1f} мс</b><small>Синий — исходные ячейки PicoDet с резервом. Зелёный — ячейки показанного варианта. Розовый — сумма итога. Линии могут перекрываться.</small><img loading=lazy src="data:image/jpeg;base64,{src}"></article>"""
 page+='</section></details>'
Path('reports/student_grid85.html').write_text(page,encoding='utf8')
