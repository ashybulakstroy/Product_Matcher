from pathlib import Path
import os,json,numpy as np
t=Path(os.environ['TEMP'])
s="""<!doctype html><meta charset=utf-8><title>Grid Maker · новые алгоритмы</title><style>body{margin:4%;font:16px system-ui;color:#193848}td,th{padding:9px;border-bottom:1px solid #ccc;text-align:right}th{background:#e2f1f4}summary{cursor:pointer;margin:16px}</style><h1>Grid Maker · новые варианты поиска таблицы</h1><p>CPU. От чтения до сетки и области суммы, включая резервный PicoDet. Без загрузки моделей и OCR. Время в мс. Сравнение с сохранёнными результатами CPU --fast-grid. Прошлые варианты не перезапускались, нагрузка между сериями могла различаться.</p><p>Без резерва — сетка принята и найдена область суммы без возврата к PicoDet. Расхождение — изменение статуса, числа строк, столбцов или статуса итога. Сдвиг — максимум по точкам ячеек совпадающих структур. Эталонной разметки нет.</p>"""
for group,keys,n in [('wa',['onnx','yolo','rlsa','projection','fld'],4),('full',['onnx','yolo','rlsa'],85)]:
 names=['15:50:58','16:04:25','16:33:27','16:52:02'] if n==4 else [Path(json.loads(x)['file']).parent.name[:8] for x in (t/'grid38_installed85.jsonl').read_text().splitlines()]
 s+=f'<h2>{n} фото · {8//n if n==4 else 1} прохода на фото</h2><table><tr><th>Алгоритм<th>Мин<th>Медиана<th>P95<th>Макс<th>Без резерва<th>Расхождения<th>Сдвиг, px'
 extra=''
 for k in keys:
  rows=json.loads((t/f'new38_{group}_{k}.json').read_text())
  v=np.array([x[1] for x in rows]).reshape(-1,n).mean(0)
  diff=[x[0] for x in rows if not x[4]]
  title=dict(onnx='YOLO26n TableBank · ONNX',yolo='YOLO26n TableBank · PyTorch',rlsa='RLSA',projection='Проекции',fld='FLD + группировка')[k]
  print(group,k,np.percentile(v,[0,50,95,100]),sum(x[3] for x in rows),diff,max(x[5] for x in rows),sum(x[5]>5 for x in rows))
  s+=f'<tr><td>{title}'+''.join(f'<td>{x:.1f}' for x in np.percentile(v,[0,50,95,100]))+f'<td>{sum(x[3] for x in rows)}/{len(rows)}<td>{len(diff)}<td>{max(x[5] for x in rows):.2f}'
  extra+=f'<details><summary>{title} · все замеры</summary><table><tr><th>№<th>Фото<th>Полное время<th>Чтение и поиск<th>Резерв<th>Структура<th>Сдвиг, px'
  for i,ms,dt,ok,same,gap,route in rows:
   extra+=f'<tr><td>{i}<td>{names[i-1]}<td>{ms:.1f}<td>{dt:.1f}<td>{"нет" if ok else "да"}<td>{"совпала" if same else "расхождение"}<td>{round(gap,2) if same and route!="fairscan_no_grid" else "—"}'
  extra+='</table></details>'
 s+='</table>'+extra
Path('reports/new_routes.html').write_text(s,encoding='utf8')
