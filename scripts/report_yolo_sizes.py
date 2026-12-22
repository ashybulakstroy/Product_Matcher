"""Render saved benchmark_yolo_sizes results without running detection."""
from pathlib import Path
import json,os,numpy as np
T=Path(os.environ['TEMP'])
s="""<!doctype html><meta charset=utf-8><title>YOLO26n · размер входа</title><style>body{font:16px system-ui;color:#18394b;background:#f2f6f7;margin:4%}table{border-collapse:collapse;background:white}th,td{padding:9px;border-bottom:1px solid #dde6ec;text-align:right}th{background:#17445b;color:white}summary{cursor:pointer;padding:8px}p{max-width:1000px}</style><h1>YOLO26n TableBank · ONNX Runtime 1.24.4</h1><p>CPU или DirectML для YOLO. Остальная обработка на CPU. Время в мс от чтения до проверки итога, включая резервный PicoDet. Без загрузки моделей, синтетического прогрева и OCR. Для WhatsApp сначала усреднены два прохода каждого фото. Поиск — медиана времени одного вызова детектора по всем запускам.</p><p>Сравнение с сохранённой сеткой CPU Grid Maker. Расхождение — другой статус сетки или итога, число строк или столбцов. Сдвиг — максимум расстояния между соответствующими точками при совпадении структуры. Совпадение не гарантирует точности по эталону. Номера соответствуют исходной выборке из 85 чеков без белого кадра.</p>"""
for group,n in [('wa',4),('full',85)]:
 names=['15:50:58','16:04:25','16:33:27','16:52:02'] if n==4 else [Path(json.loads(l)['file']).parent.name[:8] for l in (T/'grid38_installed85.jsonl').read_text().splitlines()]
 s+=f'<h2>{n} фото · '+('два прохода' if n==4 else 'один проход')+'</h2><table><tr><th>Режим<th>Мин<th>Медиана<th>P95<th>Макс<th>Поиск<th>Без резерва<th>Расхождения<th>Сдвиг, px'
 extra=''
 for k in (['cpu320','dml320'] if n==4 else [])+['cpu416','dml416','cpu512','dml512','dml640']:
  rows=json.loads((T/f'ys38_{group}_{k}.json').read_text())
  assert len(rows)==(8 if n==4 else 85)
  v=np.array([r[1] for r in rows]).reshape(-1,n).mean(0)
  title=k.replace('cpu','CPU ').replace('dml','DirectML ')
  bad=[r[0] for r in rows if not r[4]]
  s+=f'<tr><td>{title}'+''.join(f'<td>{q:.1f}' for q in [*np.percentile(v,[0,50,95,100]),np.median([r[2] for r in rows])])+f'<td>{sum(r[3] for r in rows)}/{len(rows)}<td>{len(bad)}<td>{max(r[5] or 0 for r in rows):.2f}'
  extra+=f'<details><summary>{title} · сдвиг свыше 5 px на № {[r[0] for r in rows if (r[5] or 0)>5]} · расхождения {bad or "отсутствуют"}</summary><table><tr><th>№<th>Фото<th>Время<th>Поиск<th>Резерв<th>Маршрут<th>Строк CPU<th>Строк тест<th>Сдвиг'
  for i,ms,dt,native,same,gap,route,a,b in rows:
   extra+=f'<tr><td>{i}<td>{names[i-1]}<td>{ms:.1f}<td>{dt:.1f}<td>{"нет" if native else "да"}<td>{route}<td>{a}<td>{b}<td>{round(gap,2) if gap is not None else "—"}'
  extra+='</table></details>'
  if n==85:print(k,'differences',[(r[0],r[7],r[8]) for r in rows if not r[4]],'shift>5',sum((r[5] or 0)>5 for r in rows))
 s+='</table>'+extra
(Path(__file__).resolve().parents[1]/'reports/yolo_sizes.html').write_text(s,encoding='utf8')

