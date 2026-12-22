"""Offline GridLocator-only selection; never writes collector verdicts."""
import argparse
import base64
import html
import json
from collections import Counter
from pathlib import Path
from hashlib import sha256
import cv2
import numpy as np
from . import collector as c


def geometry_rejection(d):
    g = d['geometry']
    if g['state'] != 'candidate_supported':
        return 'partial_grid'
    # Keep structural footer evidence, not its OCR value.
    if g['total_state'] != 'boxed_candidate' or (d.get('footer_focus') or {}).get('status') != 'grid_boxed_total':
        return 'footer_geometry'
    # Direct/PicoDet routes do not measure printed-line support. Treat a
    # missing value as unconfirmed instead of failing the whole job.
    rows, cols = g.get('line_support') or (0, 0)
    if (rows or 0) < .45 or (cols or 0) < .45:
        return 'weak_lines'
    ordinals = g.get('printed_ordinals', {})
    if ordinals.get('status') != 'consistent':
        return 'ordinals'
    numbers = {m['row']: m['value'] for m in ordinals['final']['matches']}
    products = 0
    for i, row in enumerate(d['rows'], 1):
        if row['kind'] == 'product':
            products += 1
            if numbers.get(i) != products:
                return 'ordinals'
        elif row['kind'] != 'tax' or i != len(d['rows']):
            return 'unexpected_row'
    return None if products else 'no_products'


def scan(folder, control_dir=c.ROOT/'data/input'):
    held, seen = c.controls(control_dir), c.control_pixels(control_dir)
    # Strict samples first, so relaxed duplicates cannot displace them.
    jobs = sorted(p.parent for p in folder.glob('*/receipt.json'))
    def priority(job):
        try:
            return (c.read(job/c.VERDICT).get('tier') not in c.ACCEPT, job.name)
        except Exception:
            return (True, job.name)
    for job in sorted(jobs, key=priority):
        result = {'job':job.name}
        try:
            d = c.read(job/'receipt.json')
            if (job/'receipt_edited.json').exists():
                yield dict(result, reason='edited'), None; continue
            if d.get('cache', {}).get('hit'):
                yield dict(result, reason='duplicate'), None; continue
            reason = geometry_rejection(d)
            if reason:
                yield dict(result, reason=reason), None; continue
            if sha256((job/'input.bin').read_bytes()).hexdigest() in held:
                yield dict(result, reason='control'), None; continue
            image = cv2.imdecode(np.fromfile(job/'original.png', np.uint8), cv2.IMREAD_COLOR)
            if image is None: raise ValueError('decode failed')
            key = sha256(image).hexdigest()
            if key in seen:
                yield dict(result, reason='duplicate_or_control_pixels'), None; continue
            with np.load(job/'grid_mesh.npz', allow_pickle=False) as mesh:
                box = c.bounds(mesh, image, len(d['rows']))
            if box is None:
                yield dict(result, reason='mesh_or_clipping'), None; continue
            seen.add(key)
            yield dict(result, box=box, pixels=key, tier='SILVER' if d['geometry']['routing']['decision']=='fastest_grid' else 'HARD'), image
        except Exception as exc:
            yield dict(result, reason='invalid_artifacts', detail=str(exc)), None


def verified(folder, control_dir=c.ROOT/'data/input'):
    for row, image in scan(folder, control_dir):
        if image is not None:
            yield image, np.asarray(row['box'], dtype=np.float32)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, default=c.output_directory())
    p.add_argument('--control', type=Path, default=c.ROOT/'data/input')
    p.add_argument('--report', type=Path, default=c.ROOT/'reports/fastest_training/filter_v11')
    a=p.parse_args()
    if not a.dataset.is_dir() or not a.control.is_dir(): p.error('Missing dataset/control directory')
    strict={sha256(im).hexdigest() for im,_ in c.verified(a.dataset,a.control)}
    rows=[]
    for row, im in scan(a.dataset,a.control):
        row['additional']=im is not None and row['pixels'] not in strict
        rows.append(row)
    accepted={r['pixels'] for r in rows if 'box' in r}
    summary=dict(strict=len(strict), relaxed=len(accepted), additional=len(accepted-strict), lost=len(strict-accepted))
    a.report.mkdir(parents=True,exist_ok=True)
    (a.report/'report.json').write_text(json.dumps(dict(summary=summary,rows=rows),ensure_ascii=False,indent=2),encoding='utf8')
    (a.report/'report.html').write_text(report_html(a.dataset, summary, rows), encoding='utf8')
    print(summary)


REASONS={
 'edited':'исправлено вручную',
 'duplicate':'повторное фото (кеш или совпадение пикселей)',
 'control':'контрольная выборка',
 'duplicate_or_control_pixels':'дубликат или контрольная фотография',
 'partial_grid':'неполная сетка',
 'footer_geometry':'структура области итога',
 'weak_lines':'слабая опора на печатные линии',
 'ordinals':'нумерация строк',
 'unexpected_row':'неожиданный тип строки',
 'no_products':'нет товарных строк',
 'mesh_or_clipping':'сетка или обрезка кадра',
 'invalid_artifacts':'повреждённые артефакты'}


def overlay_card(dataset, row):
    job=dataset/row['job']
    image=cv2.imdecode(np.fromfile(job/'original.png',np.uint8),cv2.IMREAD_COLOR)
    if image is None: raise ValueError('decode failed')
    vis=image.copy(); h,w=vis.shape[:2]; x,y,X,Y=row['box']
    mesh=False
    try:
        with np.load(job/'grid_mesh.npz',allow_pickle=False) as m:
            cv2.polylines(vis,list(m['cells'].reshape(-1,32,2).round().astype(np.int32)),True,(255,160,0),1,cv2.LINE_AA)
            mesh=True
    except (OSError,KeyError,ValueError): pass
    cv2.rectangle(vis,(round(x*w),round(y*h)),(round(X*w),round(Y*h)),(0,180,0),3,cv2.LINE_AA)
    ok,buf=cv2.imencode('.jpg',vis,[cv2.IMWRITE_JPEG_QUALITY,78])
    if not ok: raise ValueError('encode failed')
    uri='data:image/jpeg;base64,'+base64.b64encode(buf.tobytes()).decode('ascii')
    old='нет'
    try:
        v=c.read(job/c.VERDICT); old=f"{v.get('tier')} / {REASONS.get(v.get('reason'),v.get('reason')) or 'без причины'}"
    except (OSError,ValueError): pass
    legend=[f'<span><i class="sw box"></i> зелёная рамка — область таблицы, принятая V11: {x:.4f}, {y:.4f}, {X:.4f}, {Y:.4f}</span>']
    if mesh: legend.append('<span><i class="sw mesh"></i> голубые линии — ячейки сохранённой сетки grid_mesh.npz</span>')
    legend.append('<span class="note">Рамка и линии сетки могут перекрываться.</span>')
    return (f'<article><h3>{html.escape(row["job"])}</h3>'
            f'<p class="meta">tier {html.escape(row["tier"])} · прежний вердикт: {html.escape(old)}</p>'
            f'<figure><img src="{uri}" alt="чек {html.escape(row["job"])}">'
            f'<figcaption class="legend">{"".join(legend)}</figcaption></figure></article>')


def report_html(dataset, summary, rows):
    cards=[]
    for r in rows:
        if not r['additional']: continue
        try: cards.append(overlay_card(dataset,r))
        except Exception as exc: cards.append(f'<article><h3>{html.escape(r["job"])}</h3><p class="meta">Не удалось построить наложение: {html.escape(str(exc))}</p></article>')
    counts=Counter(r.get('reason') or 'принято' for r in rows)
    summary_rows=''.join(f'<tr><td>{label}</td><td>{summary[key]}</td></tr>' for label,key in (
        ('Строгий отбор collector.verified','strict'),('Отбор V11','relaxed'),
        ('Дополнительно принято','additional'),('Потеряно строгих','lost')))
    reason_rows=''.join(f'<tr><td>{html.escape(REASONS.get(k,k))}</td><td>{v}</td></tr>' for k,v in sorted(counts.items(),key=lambda kv:(-kv[1],kv[0])))
    rejected=''.join(f'<tr><td>{html.escape(r["job"])}</td><td>{html.escape(REASONS.get(r.get("reason"),r.get("reason","")))}<br><code>{html.escape(r.get("reason",""))}</code></td><td>{html.escape(r.get("detail",""))}</td></tr>' for r in rows if 'box' not in r)
    style=('body{font:16px system-ui,sans-serif;margin:0;background:#f1f5f9;color:#0f172a}'
           'main,header,footer,section{max-width:1200px;margin:0 auto;padding:0 24px}'
           'header{padding-top:32px}footer{padding:24px;color:#64748b;font-size:13px}'
           'h1{font-size:26px;margin:0 0 8px}h2{margin:32px auto 8px;max-width:1200px;padding:0 24px}'
           'table{border-collapse:collapse;background:#fff;border-radius:8px;overflow:hidden;margin:12px 0}'
           'td,th{padding:8px 12px;border-bottom:1px solid #e2e8f0;text-align:left;vertical-align:top}'
           'th{background:#e2e8f0}code{font-size:12px;color:#475569}'
           'main{display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:16px;padding-bottom:24px}'
           'article{background:#fff;padding:16px;border-radius:12px;overflow-wrap:anywhere}'
           'article h3{font-size:14px;margin:0 0 4px}.meta{font-size:13px;color:#475569;margin:0 0 8px}'
           'figure{margin:0}figure img{width:100%;display:block;border-radius:6px}'
           '.legend{display:flex;flex-direction:column;gap:6px;font-size:13px;color:#334155;margin-top:8px}'
           '.sw{display:inline-block;width:22px;height:4px;border-radius:2px;vertical-align:middle;margin-right:6px}'
           '.sw.box{background:#00b400;height:6px}.sw.mesh{background:#00a0ff}.note{color:#64748b}'
           'details{margin:16px 0 32px}summary{cursor:pointer;font-weight:600}')
    return ('<!doctype html><html lang="ru"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            f'<title>GridLocator V11 — отбор</title><style>{style}</style></head><body>'
            '<header><h1>GridLocator V11 — отбор кадров для тренера</h1>'
            '<p>Офлайн-отчёт: обучение не запускается, <code>grid_training.json</code>, OCR Memory и модели не изменяются. '
            'Строгий и V11-отбор считаются по уникальным изображениям (SHA-256 пикселей).</p>'
            f'<table><tr><th>Показатель</th><th>Кадров</th></tr>{summary_rows}</table></header>'
            f'<h2>Дополнительно принятые фотографии ({len(cards)})</h2>'
            '<p>Показаны только кадры, которых нет в строгом отборе. У каждой фотографии своя легенда.</p>'
            f'<main>{"".join(cards)}</main>'
            '<section><h2>Сводка причин</h2>'
            f'<table><tr><th>Причина</th><th>Заданий</th></tr>{reason_rows}</table>'
            f'<details><summary>Отклонённые задания ({sum(1 for r in rows if "box" not in r)})</summary>'
            '<table><tr><th>Задание</th><th>Причина</th><th>Детали</th></tr>'
            f'{rejected}</table></details></section>'
            '<footer>Проверьте каждую новую рамку вручную и убедитесь, что потерянных строгих кадров нет (lost = 0).</footer>'
            '</body></html>')

if __name__=='__main__': main()
