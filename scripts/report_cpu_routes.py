"""Build the standalone CPU comparison from benchmark_cpu_routes.py runs in TEMP."""
import base64
import html
import json
import os
from pathlib import Path
import cv2
import numpy as np

tmp = Path(os.environ['TEMP'])
reports = Path(__file__).resolve().parents[1]/'reports'
names = dict(base='Исходный ONNX Runtime',ovpure='OpenVINO FP32',ov='OpenVINO + LUT',
             int8='OpenVINO INT8 обе модели',slim='U-Net без 4 блоков, OpenVINO',
             geo='Геометрия',logits='OpenVINO без Softmax U-Net',hybrid='OpenVINO U-Net INT8',
             pico8='OpenVINO PicoDet INT8 без Softmax U-Net',ovgeo='OpenVINO + геометрия',
             ort8='ONNX Runtime INT8 обе модели',fastgeo='Геометрия A + LUT',
             tuned='Геометрия B + LUT',lut='Таблица нормализации PicoDet')
def delta(x,y):
    if (x['rows'],x['cols'],x['state'],x['total']['state'])!=(y['rows'],y['cols'],y['state'],y['total']['state']):
        return -1
    if not x['cells']:
        return 0.
    return float(np.linalg.norm(np.asarray(x['cells'])-y['cells'],axis=-1).max())

def display(v):
    return f'{v:.1f}'

def table(headers,rows):
    return '<div><table><thead><tr>'+''.join('<th>'+x+'</th>' for x in headers.split('|'))+'</tr></thead><tbody>'+''.join('<tr>'+''.join('<td>'+str(x)+'</td>' for x in row)+'</tr>' for row in rows)+'</tbody></table></div>'

def compare(key,title,offset=0,detail=False):
    d=json.loads((tmp/f'cpu38_{key}.json').read_text('utf8'))
    data=d['data']
    count=len(d['files'])
    n=len(data['base'])//count
    lines=[]
    med={}
    for k,v in data.items():
        med[k]=np.median(np.asarray([r['ms'] for r in v]).reshape(n,count),axis=0)
        t=med[k][offset:]
        shift=np.array([delta(a,b) for a,b in zip(data['base'],v)]).reshape(n,count)[:,offset:]
        changes=int((shift<0).any(axis=0).sum())
        geo=sum(r['route']=='geometry' for r in v[offset:count])
        lines.append([names[k],*map(display,np.percentile(t,[0,50,95,100])),f'{np.median(med["base"][offset:])/np.median(t):.2f}×',geo,changes,display(shift.max())])
    print(key,offset,lines,flush=True)
    s=f'<h2>{title}</h2><p>{count-offset} фото · {n} проходов на вариант</p>'+table('Вариант|Мин|Медиана|P95|Макс|Ускорение|Без U-Net|Расхождения|Макс. сдвиг, px',lines)
    if not detail:
        return s
    passes=[]
    for j in range(n):
        times = [np.median([r['ms'] for r in data[k][j*count:(j+1)*count]]) for k in ('base','tuned')]
        passes.append([j+1,*map(display,times),f'{times[0]/times[1]:.2f}×'])
    s+='<details><summary>Разброс медиан по проходам</summary>'+table('Проход|Исходный|Геометрия B + LUT|Ускорение',passes)+'</details>'
    rows=[]
    dif=[]
    for i,path in enumerate(d['files']):
        a,b=data['base'][i],data['tuned'][i]
        label=Path(path).name if count==4 else Path(path).parent.name
        dist=delta(a,b)
        dif.append(dist)
        rows.append([i+1,html.escape(label),display(med['base'][i]),display(med['tuned'][i]),b['route'],b['state'],len(b['cells']),display(dist)])
    s+='<details><summary>По каждому файлу</summary>'+table('№|Файл или папка|Было|Стало|Маршрут|Статус|Ячеек|Сдвиг, px',rows)+'</details>'
    for i in (range(count) if count==4 else np.argsort(dif)[-5:][::-1]):
        im=cv2.imdecode(np.fromfile(d['files'][i],np.uint8),cv2.IMREAD_COLOR)
        a,b=data['base'][i],data['tuned'][i]
        for result,color,width in [(a,(235,115,10),4),(b,(10,120,245),2)]:
            for cell in result['cells']:
                cv2.polylines(im,[np.rint(cell).astype(np.int32)],True,color,width,cv2.LINE_AA)
        buf=cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,86])[1]
        route='геометрия B' if b['route']=='geometry' else 'резервный U-Net'
        s+=f'<details><summary>№{i+1} · {route} · сдвиг до {dif[i]:.2f} px</summary><p><b style="color:#0969bf">Синий</b> — ячейки исходного Grid Maker с U-Net. <b style="color:#bd5400">Оранжевый</b> — ячейки варианта B с LUT ({route}). Линии могут перекрываться. Показан первый проход.</p><img src="data:image/jpeg;base64,{base64.b64encode(buf).decode()}"></details>'
    return s

doc="""<!doctype html><html lang="ru"><meta charset=utf-8><title>Grid Maker · CPU</title><style>body{margin:4%;font:16px system-ui;color:#17334b;background:#f4f7fa}table{border-collapse:collapse;background:white;width:100%}div{overflow:auto}th,td{text-align:right;padding:10px;border-bottom:1px solid #dbe3eb;white-space:nowrap}td:first-child,th:first-child{text-align:left}th{background:#193855;color:white}summary{cursor:pointer;padding:10px}details{background:white;margin:6px 0;padding:5px}img{max-width:100%}p{line-height:1.5;max-width:1050px}h2{margin-top:2em}</style><h1>Grid Maker · скорость на CPU</h1><p>Время в мс от чтения фото до определения области итога, без OCR, загрузки моделей и отрисовки. Для каждого фото взята медиана проходов, затем перцентили по снимкам. Варианты чередовались в случайном порядке. Сравнивайте скорости внутри одной серии.</p><p>Расхождение означает изменение статуса сетки или итога, числа строк или столбцов хотя бы раз. Сдвиг — максимум по вершинам ячеек при совпавшей структуре. Без U-Net — число успешных геометрических маршрутов первого прохода. LUT — таблица нормализации для PicoDet. Варианты OpenVINO и INT8, кроме чистого OpenVINO FP32, используют LUT.</p><p>Первые 12 из 85 снимков использованы для калибровки INT8. Геометрия B настроена на этой подборке. Сравнение с исходным алгоритмом не является независимой проверкой точности. После таблиц подтверждения доступны все замеры по файлам и сравнение сеток для новых фото и пяти наибольших сдвигов.</p>"""
doc+=compare('confirm','Новые фотографии · повторная проверка',detail=True)
doc+=compare('fullconfirm','Основная подборка · повторная проверка',detail=True)
doc+=compare('pilot','Первичная проверка · исходная геометрия')
doc+=compare('geom','Уточнение фильтра линий · вариант A')
doc+=compare('full','Первая проверка на основной подборке')
doc+=compare('full','Без калибровочных снимков INT8',12)
(reports/'cpu_routes.html').write_text(doc+'</html>',encoding='utf8')
