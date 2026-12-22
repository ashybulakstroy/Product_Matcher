"""Offline measurements; never modify model weights or receipt artifacts."""
from .iq_input_quality import input_cropped
import hashlib, json, math
from pathlib import Path
from statistics import median
from datetime import datetime, timezone
from html import escape

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda:f.read(1048576),b''): h.update(block)
    return h.hexdigest()

def unique_observations(folder):
    groups={}; missing=0; errors=[]; cropped=set()
    for p in sorted(Path(folder).glob('*/receipt.json')):
        try:
            d=json.loads(p.read_text(encoding='utf-8')); g=d.get('geometry',{}); a=g.get('routing',{})
            if d.get('cache',{}).get('hit') or 'fastest_ms' not in a: continue
            # Exact input bytes only; do not claim perceptual uniqueness.
            f=p.parent/'input.bin'
            if not f.is_file(): missing+=1; continue
            key=digest(f)
            if input_cropped(d):
                cropped.add(key)
                continue
            ok=not a.get('fastest_error') and a.get('fastest_decision')!='invalid_bounds' and a.get('decision')=='fastest_grid' and g.get('state')=='candidate_supported'
            groups.setdefault(key,[]).append(bool(ok))
        except (OSError,ValueError,TypeError,AttributeError) as exc: errors.append(str(exc))
    return dict(cropped_unique=len(cropped), unique=len(groups), repeats=sum(len(v)-1 for v in groups.values()), supported=sum(all(v) for v in groups.values()), mixed=sum(any(v) and not all(v) for v in groups.values()), missing=missing, errors=errors)

def accuracy(model, manifest):
    import cv2, numpy as np, onnxruntime as ort
    from time import perf_counter
    from .iq_model_comparison import valid_box, score
    entries=json.loads(manifest.read_text(encoding='utf-8'))
    if not isinstance(entries,list) or not entries: raise ValueError('Пустой тестовый набор')
    opts=ort.SessionOptions(); opts.intra_op_num_threads=2; opts.inter_op_num_threads=1
    s=ort.InferenceSession(str(model),opts,providers=['CPUExecutionProvider'])
    s.run(['bounds'],{'image':np.zeros((1,3,224,160),np.float32)})
    seen=set(); rows=[]; times=[]; identity=[]
    for entry in entries:
        p=manifest.parent/entry['image']; truth=entry['box']
        if not valid_box(truth): raise ValueError(f'Некорректная разметка: {p}')
        im=cv2.imdecode(np.fromfile(p,np.uint8),cv2.IMREAD_COLOR)
        if im is None: raise ValueError(f'Не читается: {p}')
        key=hashlib.sha256(str(im.shape).encode()+im.tobytes()).hexdigest()
        if key in seen: raise ValueError(f'Дубликат: {p}')
        seen.add(key); identity.append([key,truth])
        x=np.ascontiguousarray(cv2.resize(im,(160,224)).transpose(2,0,1)[None],dtype=np.float32)/255
        for _ in range(3):
            t=perf_counter(); pred=s.run(['bounds'],{'image':x})[0].reshape(-1).tolist(); times.append((perf_counter()-t)*1000)
        ok=score(pred,truth); iou=0.
        if valid_box(pred):
            inter=max(0,min(pred[2],truth[2])-max(pred[0],truth[0]))*max(0,min(pred[3],truth[3])-max(pred[1],truth[1]))
            union=(pred[2]-pred[0])*(pred[3]-pred[1])+(truth[2]-truth[0])*(truth[3]-truth[1])-inter; iou=inter/union
        rows.append(dict(image=entry['image'],ok=ok,iou=iou,pred=[v if math.isfinite(v) else None for v in pred],truth=truth))
    return dict(n=len(rows),passed=sum(r['ok'] for r in rows),mean_iou=sum(r['iou'] for r in rows)/len(rows),median_ms=median(times),test_id=hashlib.sha256(json.dumps(sorted(identity),sort_keys=True).encode()).hexdigest(),rows=rows)

def collect(folder, model, manifest, history):
    r=dict(unique=unique_observations(folder),model_sha256=digest(model) if model.is_file() else None,accuracy=None,error=None,history=[])
    try:
        if history.exists():
            r['history']=json.loads(history.read_text(encoding='utf-8'))
            if not isinstance(r['history'],list) or any(not isinstance(x,dict) or not {'model','test_id','n','passed','median_ms'}<=x.keys() for x in r['history']): raise ValueError('Некорректная история')
        if manifest:
            a=accuracy(model,manifest)
            if digest(model)!=r['model_sha256']: raise ValueError('Модель изменилась во время теста')
            r['accuracy']=a
            item=dict(model=r['model_sha256'],test_id=a['test_id'],n=a['n'],passed=a['passed'],median_ms=a['median_ms'],date=datetime.now(timezone.utc).isoformat())
            r['history']=[x for x in r['history'] if (x['model'],x['test_id'])!=(item['model'],item['test_id'])]+[item]
            history.parent.mkdir(parents=True,exist_ok=True); tmp=history.with_suffix('.tmp'); tmp.write_text(json.dumps(r['history'],ensure_ascii=False,indent=2),encoding='utf-8'); tmp.replace(history)
    except Exception as exc:
        r['error']=str(exc); r['accuracy']=None; r['history']=[]
    return r

def metrics_html(r):
    e=lambda x:escape(str(x)); u=r['unique']; n=u['unique']; a=r['accuracy']; model=r['model_sha256']; target=r.get('min_observations',30)
    out=f'<section><h2>Уникальные наблюдения и версия CNN</h2><p>Различных входных файлов для оценки: <b>{n}</b>; обрезанных уникальных файлов отдельно: {u["cropped_unique"]}; повторов: {u["repeats"]}; без файла: {u["missing"]}; ошибок чтения: {len(u["errors"])}</p><p>Успешны во всех наблюдениях: {u["supported"]} из {n}; противоречивые результаты: {u["mixed"]}.</p><progress value="{min(n,target)}" max="{target}"></progress><p>До ориентировочного порога: {max(0,target-n)}. Сравнение по байтам, не по содержанию фотографии. Версии исторических запусков неизвестны.</p><p>SHA-256 текущего файла: <code>{e(model or "не найден")}</code></p></section><section><h2>Точность границ CNN и чистое время CPU</h2>'
    if a:
        out+=f'<p>Правильные рамки: <b>{a["passed"]}/{a["n"]} ({a["passed"]/a["n"]:.1%})</b></p><progress value="{a["passed"]}" max="{a["n"]}"></progress><p>Средний IoU: {a["mean_iou"]:.1%}; медиана инференса: {a["median_ms"]:.2f} мс.</p><p>Допуск внутрь 1%, наружу 5% размера изображения. Независимость разметки должен подтвердить пользователь.</p>'
        out+='<details><summary>Ошибочные рамки</summary><ul>'+''.join(f'<li>{e(x["image"])}: IoU {x["iou"]:.1%}</li>' for x in a['rows'] if not x['ok'])+'</ul></details>'
    else: out+='<p>Не измерена. Нужен независимый набор фотографий с ручными рамками и запуск --accuracy-manifest.</p>'
    if r['error']: out+=f'<p>Ошибка проверки: {e(r["error"])}</p>'
    out+='</section><section><h2>История измерений</h2><p>Сравнивать только строки с одинаковым идентификатором теста. Это история тестов, не доказательство обучения.</p><table><tr><th>Модель</th><th>Тест</th><th>Правильно</th><th>CPU мс</th></tr>'
    for x in r['history']: out+=f'<tr><td>{e(x["model"][:12])}</td><td>{e(x["test_id"][:12])}</td><td>{e(x["passed"])}/{e(x["n"])}</td><td>{e(round(x["median_ms"],2))}</td></tr>'
    return out+'</table></section>'
