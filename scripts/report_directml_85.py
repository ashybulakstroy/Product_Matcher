"""Report one paired run of benchmark_directml.py full85, without rerunning inference."""
import argparse
import json
import os
from collections import Counter
from html import escape
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('mode', nargs='?', default='full85', choices=['full85','pico85','installed85'])
mode = parser.parse_args().mode
backend = 'splitboth' if mode=='full85' else 'split'
output = {'pico85':'directml_pico_85.html','full85':'directml_85.html',
          'installed85':'directml_integrated_85.html'}[mode]
raw = (Path(os.environ['TEMP'])/f'grid38_{mode}.jsonl').read_text('utf8')
pairs = [json.loads(line) for line in raw.splitlines()]
assert len(pairs) == len({p['file'] for p in pairs}) == 85
assert not any('error' in pair[k] for pair in pairs for k in ('cpu',backend))
cpu, gpu = ([p[k] for p in pairs] for k in ('cpu',backend))
a,b = (np.array([r['ms'] for r in batch]) for batch in (cpu,gpu))

def table(head,rows):
    return ('<div><table><thead><tr>'+''.join('<th>'+escape(k)+'</th>' for k in head.split('|'))+
            '</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+escape(str(q))+'</td>' for q in row)+'</tr>' for row in rows)+'</tbody></table></div>')

def total_gap(x,y):
    if 'amount' not in x or 'amount' not in y:
        return None
    l,r = (np.array(z['amount'],np.float32) for z in (x,y))
    return max(abs(cv2.pointPolygonTest(poly,tuple(map(float,pt)),True))
               for poly,points in ((l,r),(r,l)) for pt in points)

def fmt(x):
    return '—' if x is None else f'{x:.2f}'

rows=[]
changed=[]
shifts=[]
totals=[]
for i,(x,y) in enumerate(zip(cpu,gpu)):
    same = (all(x[k]==y[k] for k in ('state','rows','cols')) and
            x['total']['state']==y['total']['state'] and len(x['cells'])==len(y['cells']))
    if not same:
        changed.append(i+1)
    gap=None
    if same and x['cells']:
        gap=float(np.max(np.linalg.norm(np.asarray(x['cells'])-np.asarray(y['cells']),axis=-1)))
        shifts.append(gap)
    amount=total_gap(x['total'],y['total'])
    if amount is not None:
        totals.append(amount)
    rows.append([i+1,Path(pairs[i]['file']).parent.name,round(a[i],1),round(b[i],1),
                 round(a[i]-b[i],1),x['route'],y['route'],x['state'],y['state'],len(x['cells']),
                 len(y['cells']),fmt(gap),fmt(amount)])
summary=[]
for title,t,results in [('CPU',a,cpu),('DirectML + CPU',b,gpu)]:
    summary.append([title,*[f'{v:.1f}' for v in np.percentile(t,[0,50,95,100])],
                    f'{t.mean():.1f}',f'{t.sum()/1000:.2f}'])
    print(title,summary[-1],Counter(r['state'] for r in results),Counter(r['route'] for r in results))
print('diff',changed,'grid',len(shifts),max(shifts),'totals',len(totals),max(totals),'wins',sum(b<a))
print('slow',[(int(i+1),round(a[i]),round(b[i]),gpu[i]['route']) for i in np.argsort(-b)[:5]])
details=[]
geo=np.array([x['route']=='geometry' for x in cpu])
for label,mask in [('Геометрия',geo),('С U-Net',~geo)]:
    details.append([label,int(mask.sum()),*[round(float(np.median(t[mask])),1) for t in (a,b)],
                    int((b[mask]<a[mask]).sum())])
print(details)
html="""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Grid Maker · 85 чеков</title>
<style>body{font:16px/1.5 system-ui;background:#f1f5f7;color:#17354a;margin:4%}div{overflow:auto}table{border-collapse:collapse;white-space:nowrap;background:white;width:100%}td,th{padding:9px 13px;text-align:right;border-bottom:1px solid #d8e1e9}th{background:#1b435c;color:white}td:first-child,th:first-child{text-align:left}tbody tr:hover{background:#e1f4ed}p{max-width:1000px}h2{margin-top:1.6em}</style>
<h1>DirectML · 85 чеков</h1>
<p>Intel Iris Xe · ONNX Runtime 1.24.4 · --fast-grid. По одному запуску каждого варианта на снимок, порядок чередуется. Время от чтения фото до проверки итога в мс, без загрузки моделей и OCR. Прогрев на синтетическом кадре. В гибридном режиме признаки PicoDet и U-Net вычисляются через DirectML, координаты детектора и геометрия — на CPU.</p>"""
if mode!='full85':
    html=html.replace('DirectML · 85 чеков','DirectML для PicoDet · U-Net на CPU · 85 чеков').replace(
        'признаки PicoDet и U-Net вычисляются через DirectML, координаты детектора и геометрия',
        'признаки PicoDet вычисляются через DirectML, координаты детектора, геометрия и U-Net')
if mode=='installed85':
    html=html.replace('ONNX Runtime 1.24.4','ONNX Runtime CPU 1.32.0 · DirectML 1.24.4 в отдельном процессе')
html+=table('Вариант|Мин|Медиана|P95|Макс|Среднее|Сумма, с',summary)
html+=f'<p>Изменение медианы {(np.median(b)/np.median(a)-1)*100:+.1f}%, P95 {(np.percentile(b,95)/np.percentile(a,95)-1)*100:+.1f}%, общего времени {(b.sum()/a.sum()-1)*100:+.1f}%.</p>'
html+=f'<p>Гибрид быстрее на {sum(b<a)} из 85 снимков. Разовое измерение чувствительно к нагрузке. Группы определены по маршруту CPU.</p>'
html+=table('Маршрут|Фото|Медиана CPU|Медиана гибрида|Гибрид быстрее',details)
html+=f'<h2>Проверка результата</h2><p>Расхождений по статусам сетки и итога, числу строк, столбцов или ячеек — {len(changed)}. Номера — {changed or "нет"}. Смен маршрута — {sum(x["route"]!=y["route"] for x,y in zip(cpu,gpu))}. Для {len(shifts)} сопоставимых сеток максимальный сдвиг вершины — {max(shifts):.2f} px. Для {len(totals)} пар контуров итога максимальное расстояние от вершины до другой границы — {max(totals):.2f} px. Сравнение с CPU не заменяет проверку по эталону.</p>'
html+='<h2>Снимки по убыванию времени DirectML</h2><p>Положительная экономия означает, что гибрид быстрее. Отсутствие сопоставимого контура обозначено прочерком.</p>'
html+=table('№|Папка|CPU|Гибрид|Экономия|Маршрут CPU|Маршрут гибрида|Статус CPU|Статус гибрида|Ячеек CPU|Ячеек гибрида|Сетка, px|Итог, px',[rows[i] for i in np.argsort(-b)])
(ROOT/'reports'/output).write_text(html+'</html>',encoding='utf8')
