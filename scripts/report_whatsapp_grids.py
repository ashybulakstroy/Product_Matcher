"""Render the four WhatsApp photos from benchmark_cpu_routes.py gate 5 tuned screen."""
import base64
from html import escape
import json
import os
from pathlib import Path
import statistics
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(os.environ['TEMP']) / 'cpu38_gate.json'
OUT = ROOT / 'reports' / 'whatsapp_grids.html'

def polygons(cells):
    return ''.join('<polygon points="'+' '.join(f'{x:.3f},{y:.3f}' for x,y in cell)+'"/>' for cell in cells)

def card(index, path, data, count):
    raw = path.read_bytes()
    h,w = cv2.imdecode(np.frombuffer(raw,np.uint8),1).shape[:2]
    name = path.stem.split(' at ')[-1].replace('.',':')
    layers, legends, bounds = [], [], []
    for key,title,color in [('base','Исходный','#1457da'),('tuned','Без отбора','#b12fc1'),('screen','С отбором','#00886a')]:
        runs = data[key][index::count]
        result = runs[0]
        assert all(r['cells']==result['cells'] and r['total']==result['total'] for r in runs)
        cells = result['cells']
        amount = result['total']['amount']
        bounds.extend(cells+[amount])
        model = 'PicoDet + геометрия B' if result['route']=='geometry' else 'PicoDet + U-Net (повтор)'
        ms = statistics.median(r['ms'] for r in runs)
        layers.append(f'<g class="{key}" stroke="{color}">{polygons(cells)}<g class="amount">{polygons([amount])}</g></g>')
        legends.append(f'<span class="{key}"><i style="background:{color}"></i>{title} · {model} · ячейки · {ms:.0f} мс</span>')
    r = data['screen'][index]
    assert r['cells']==data['tuned'][index]['cells']
    shift = np.linalg.norm(np.array(r['cells'])-data['base'][index]['cells'],axis=-1).max()
    xy=np.concatenate(bounds)
    left,top=np.maximum(0,xy.min(axis=0)-[14,18])
    right,bottom=np.minimum([w,h],xy.max(axis=0)+[14,16])
    box=f'{left:.2f} {top:.2f} {right-left:.2f} {bottom-top:.2f}'
    image=base64.b64encode(raw).decode()
    return f"""<article data-mode="screen"><header><strong>{index+1:02} &nbsp; {escape(name)}</strong>
    <b>{r['rows']} × {r['cols']} · {len(r['cells'])} ячеек</b></header>
    <figure><svg xmlns="http://www.w3.org/2000/svg" viewBox="{box}" data-crop="{box}" data-full="0 0 {w} {h}" role="img" aria-label="Чек {name}">
    <image width="{w}" height="{h}" href="data:image/jpeg;base64,{image}"/>{''.join(layers)}</svg></figure>
    <div class="legend">{''.join(legends)}<span class="sum"><i></i>Оранжевый · Grid Maker · сумма итога</span>
    <span class="photo">Исходное фото без разметки</span></div>
    <small>Максимальный сдвиг от исходной сетки — {shift:.2f} px. Линии могут перекрываться.</small>
    <footer><button data-action="full">Весь чек</button><button data-action="zoom">Увеличить</button></footer></article>"""

def main():
    d=json.loads(DATA.read_text('utf8'))
    files=[Path(f) for f in d['files']]
    assert len(files)==4
    html="""<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
    <title>Grid Maker · 4 чека WhatsApp</title>
    <style>
    *{box-sizing:border-box}body{margin:0 auto;padding:22px;max-width:1420px;background:#edf2f4;color:#172f40;font:15px/1.4 'Segoe UI',sans-serif}
    h1{margin:0;font-size:26px}p{margin:5px 0 12px}nav,footer,header{display:flex;gap:6px;flex-wrap:wrap;align-items:center}
    nav{position:sticky;top:0;z-index:3;padding:10px 0;background:#edf2f4}button{border:1px solid #c9d6dd;border-radius:7px;padding:7px 13px;background:white;cursor:pointer;font:inherit;color:inherit}
    button[aria-pressed=true]{background:#143b51;color:white}main{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
    article{padding:15px;background:white;border-radius:12px;border:1px solid #dbe4ea}header{justify-content:space-between}
    strong{font-size:18px}b,small{font-weight:400;color:#476576}figure{margin:10px 0;background:#f4f6f7;border-radius:5px;display:grid;place-items:center}
    svg{width:100%;height:clamp(320px,37vw,510px);display:block}polygon{fill:none;stroke-width:1.55;stroke-linejoin:round;vector-effect:non-scaling-stroke}
    .amount{stroke:#e66800}.legend{display:grid;gap:3px;font-size:14px}.legend i{display:inline-block;width:15px;height:4px;margin:0 6px 3px 0}
    .sum i{background:#e66800}small{display:block;margin:5px 0 9px}footer button{font-size:13px}
    .base,.tuned,.screen,.photo,.sum{display:none}
    [data-mode=screen] .screen,[data-mode=tuned] .tuned,[data-mode=base] .base,[data-mode=photo] .photo,
    [data-mode=both] .base,[data-mode=both] .screen,article:not([data-mode=photo]) .sum{display:block}
    [data-mode=both] .screen polygon{stroke-dasharray:6 5}[data-mode=both] .base polygon{stroke-width:2.5}
    article.large{grid-column:1/-1}article.large svg{height:auto;max-height:none}article.full:not(.large) svg{height:78vh}
    @media(max-width:800px){main{grid-template-columns:1fr}body{padding:9px}nav button{padding:5px;font-size:13px}svg{height:auto}}
    </style><h1>Grid Maker · 4 чека WhatsApp</h1>
    <p>12 декабря 2026 · По умолчанию показан режим <b>--fast-grid</b>. Сетки быстрых вариантов совпали на всех четырёх фото.
    Время — медиана пяти проходов без OCR. В число строк входит шапка таблицы, итог выделен отдельно.</p>
    <nav><button data-mode="screen" aria-pressed="true">С отбором</button><button data-mode="tuned">Без отбора</button>
    <button data-mode="base">Исходный U-Net</button><button data-mode="both">Наложить исходный и быстрый</button>
    <button data-mode="photo">Чистое фото</button></nav><main>"""
    html+=''.join(card(i,p,d['data'],len(files)) for i,p in enumerate(files))
    html+='</main>'
    html+='''<script>
    const all=s=>document.querySelectorAll(s);
    all('nav button').forEach(b=>b.onclick=()=>{
        all('nav button').forEach(x=>x.setAttribute('aria-pressed',String(x===b)));
        all('article').forEach(a=>a.dataset.mode=b.dataset.mode);
    });
    all('article').forEach(a=>{
        const svg=a.querySelector('svg');
        const full=a.querySelector('[data-action=full]'),zoom=a.querySelector('[data-action=zoom]');
        full.onclick=()=>{const on=a.classList.toggle('full');svg.setAttribute('viewBox',on?svg.dataset.full:svg.dataset.crop);full.textContent=on?'Только таблица':'Весь чек'};
        zoom.onclick=()=>{const on=a.classList.toggle('large');zoom.textContent=on?'Уменьшить':'Увеличить';a.scrollIntoView({block:'center'})};
    });
    </script></html>'''
    OUT.write_text(html,encoding='utf8')
    print(OUT,OUT.stat().st_size)

if __name__=='__main__':
    main()
