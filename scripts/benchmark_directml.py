"""Run in the project venv; keep the DirectML wheel separate from the CPU install.

.venv/Scripts/python.exe -m pip install --target "$env:TEMP/grid38_directml_1244" --no-deps onnxruntime-directml==1.24.4
.venv/Scripts/python.exe scripts/benchmark_directml.py dml
.venv/Scripts/python.exe scripts/benchmark_directml.py stock
.venv/Scripts/python.exe scripts/benchmark_directml.py split
.venv/Scripts/python.exe scripts/benchmark_directml.py report
.venv/Scripts/python.exe scripts/benchmark_directml.py full85
.venv/Scripts/python.exe scripts/benchmark_directml.py pico85
"""
import sys
import os
import time
import random
import json
from collections import Counter
from pathlib import Path
from html import escape

import numpy as np

TEMP = Path(os.environ['TEMP'])
ROOT = Path(__file__).resolve().parents[1]
FILES = sorted((ROOT/'data/input').glob('WhatsApp*.jpeg'))
REPEATS = 5

def benchmark(mode):
    if mode!='stock':
        sys.path.insert(0,str(TEMP/'grid38_directml_1244'))
    import onnxruntime as ort
    from batch_receipt_grid import (cv2, model, FairScanPaper, LongReceiptFallback,
                                    ReceiptValidator, read_image, solve)
    from fast_receipt_grid import FastDetector, solve_routed
    cv2.setNumThreads(4)
    print(mode,ort.__version__,ort.get_available_providers(),flush=True)
    if mode!='stock' and 'DmlExecutionProvider' not in ort.get_available_providers():
        raise RuntimeError('DirectML unavailable')
    paired = mode in ('full85','pico85')
    if not paired:
        assert len(FILES)==4
    fallback=LongReceiptFallback(FairScanPaper())
    segmenter=model()
    detector=ReceiptValidator(allow_spinning=False)
    sessions={'cpu': (detector.session,segmenter.session.session)}
    profiles={}
    def gpu(path,profile=False):
        opts=ort.SessionOptions()
        opts.execution_mode=ort.ExecutionMode.ORT_SEQUENTIAL
        opts.enable_mem_pattern=False
        opts.intra_op_num_threads=4
        opts.inter_op_num_threads=1
        opts.add_session_config_entry('session.intra_op.allow_spinning','0')
        opts.log_severity_level=3
        if profile:
            opts.enable_profiling=True
            opts.profile_file_prefix=str(TEMP/('grid38profile_'+path))
        engine=ort.InferenceSession(str((TEMP if path=='grid38_features' else ROOT/'models')/(path+'.onnx')),sess_options=opts,
            providers=[('DmlExecutionProvider',{'device_id':0}),'CPUExecutionProvider'])
        engine.disable_fallback()
        if engine.get_providers()[0]!='DmlExecutionProvider':
            raise RuntimeError('DirectML failed to initialize')
        return engine

    def execute(name,photo):
        kind,backend=name.split('/')
        ds,segmenter.session.session=sessions[backend]
        det=object.__new__(FastDetector if kind=='fast' else ReceiptValidator)
        det.session=ds
        solver=solve_routed if kind=='fast' else solve
        t=time.perf_counter()
        im=read_image(photo)
        result=solver(im,det,segmenter,begin=t,missing_table_fallback=fallback)
        ms=(time.perf_counter()-t)*1000
        return dict(ms=ms,state=result['state'],route=result['route'],cells=result['cells'],
                    rows=result.get('row_count'),cols=result.get('columns'),
                    total=result['total_row'],timing=result['timings_ms'])
    if mode=='dml':
        paths=['picodet_layout_1x_table','unet']
        sessions['profile']=tuple(gpu(p,True) for p in paths)
        for f in FILES:
            execute('normal/profile',f)
        for path,engine in zip(paths,sessions.pop('profile')):
            events=json.loads(Path(engine.end_profiling()).read_text('utf8'))
            nodes=Counter(e['args']['provider'] for e in events if e.get('cat')=='Node' and e.get('args',{}).get('provider'))
            print(path,nodes,flush=True)
            if not nodes['DmlExecutionProvider']:
                raise RuntimeError('No GPU events recorded')
            profiles[path]=dict(nodes)
        del engine
        cpu_d,cpu_s=sessions['cpu']
        d,s=(gpu(p) for p in paths)
        sessions.update(pico=(d,cpu_s),unet=(cpu_d,s),both=(d,s))
    if mode=='split' or paired:
        sys.path.insert(0,str(TEMP/'ov38libs'))
        import onnx
        source=str(ROOT/'models'/'picodet_layout_1x_table.onnx')
        graph=onnx.load(source).graph
        outputs=[node.input[0] for node in graph.node if node.op_type=='Split'][:4]
        onnx.utils.extract_model(source,str(TEMP/'grid38_features.onnx'),['image'],outputs)
        onnx.utils.extract_model(source,str(TEMP/'grid38_boxes.onnx'),outputs+['scale_factor'],
                                 [x.name for x in graph.output])
        features=gpu('grid38_features')
        opts=ort.SessionOptions()
        opts.intra_op_num_threads=4
        opts.add_session_config_entry('session.intra_op.allow_spinning','0')
        boxes=ort.InferenceSession(str(TEMP/'grid38_boxes.onnx'),opts,providers=['CPUExecutionProvider'])
        class Split:
            def run(self,_,feeds):
                values=features.run(None,{'image':feeds['image']})
                return boxes.run(None,dict(zip(outputs,values),scale_factor=feeds['scale_factor']))
        sessions['split']=(Split(),sessions['cpu'][1])
        if mode!='pico85':
            sessions['splitboth']=(Split(),gpu('unet'))
    if paired:
        hybrid='split' if mode=='pico85' else 'splitboth'
        from printed_rule_grid import line_mask
        from batch_receipt_grid import unique_cases
        source = Path('C:/Work/Prj_36_OCR2/data/output')
        files = [x['photo'] for x in unique_cases(source)
                 if x['case'] not in {'2707e4be7e664e75a4b1eef7f26e5fb4',
                                      '8711fd4316704ae9a5a3b0a4a6501272'}]
        assert len(files)==85
        previous = TEMP/'cpu38_fullgate.json'
        if previous.exists():
            assert files==[Path(f) for f in json.loads(previous.read_text('utf8'))['files']]
        blank=np.full((512,384,3),255,np.uint8)
        fallback.paper_model.locate(blank)
        for backend in ('cpu',hybrid):
            detector.session,segmenter.session.session=sessions[backend]
            detector.table(blank)
            line_mask(segmenter,blank,512)
        print('Ready:',len(files),'files, one pass per backend',flush=True)
        with (TEMP/f'grid38_{mode}.jsonl').open('w',encoding='utf8') as log:
            for i,f in enumerate(files):
                order=['cpu',hybrid] if i%2==0 else [hybrid,'cpu']
                result={'file':str(f),'version':ort.__version__,'first':order[0]}
                for backend in order:
                    try:
                        result[backend]=execute('fast/'+backend,f)
                    except Exception as exc:
                        result[backend]={'error':str(exc)}
                        print(i+1,backend,str(exc)[:160],flush=True)
                print(json.dumps(result),file=log,flush=True)
                if (i+1)%20==0 or i==84:
                    print(i+1,'of 85',flush=True)
        return
    cases=[k+'/'+b for k in ('normal','fast') for b in sessions]
    results={k:[] for k in cases}
    # Warm every photo shape before collecting samples.
    for name in cases:
        for f in FILES:
            execute(name,f)
    rng=random.Random(38)
    for n in range(REPEATS):
        for f in FILES:
            order=cases.copy()
            rng.shuffle(order)
            for name in order:
                results[name].append(execute(name,f))
        print('pass',n+1,flush=True)
    payload=dict(version=ort.__version__,files=[f.name for f in FILES],profiles=profiles,data=results)
    (TEMP/f'grid38_{mode}.json').write_text(json.dumps(payload),encoding='utf8')
    for name,rr in results.items():
        m=np.median(np.asarray([r['ms'] for r in rr]).reshape(-1,4),axis=0)
        print(name,m.round(1),np.percentile(m,[50,95]).round(1),Counter(r['route'] for r in rr))

if __name__=='__main__' and sys.argv[1] in ('dml','stock','split','full85','pico85'):
    benchmark(sys.argv[1])

def report():
    import cv2
    def border_gap(left,right):
        a,b=(np.asarray(p,np.float32) for p in (left,right))
        return max(abs(cv2.pointPolygonTest(poly,tuple(map(float,pt)),True))
                   for poly,points in ((a,b),(b,a)) for pt in points)
    runs=[json.loads((TEMP/f'grid38_{m}.json').read_text('utf8')) for m in ('dml','split','stock')]
    dml,split,stock=runs
    assert dml['files']==split['files']==stock['files']==[f.name for f in FILES]
    labels={'cpu':'CPU','pico':'GPU · PicoDet','unet':'GPU · U-Net','both':'GPU · обе модели',
            'split':'Гибридный PicoDet','splitboth':'Гибридный PicoDet + U-Net GPU'}
    doc="""<!doctype html><html lang="ru"><meta charset="utf-8"><title>Grid Maker · DirectML</title>
    <style>body{margin:4%;font:16px system-ui;background:#f3f6f8;color:#173147}table{background:white;width:100%;border-collapse:collapse;white-space:nowrap}td,th{padding:10px;text-align:right;border-bottom:1px solid #dbe5ed}td:first-child,th:first-child{text-align:left}th{background:#1d435e;color:white}p{max-width:1050px;line-height:1.5}div{overflow:auto}summary{cursor:pointer}h2{margin-top:2em}</style>
    <h1>Grid Maker · DirectML на Intel Iris Xe</h1>
    <p>Четыре фотографии WhatsApp, пять проходов после прогрева. Время в мс от чтения файла до проверки области итога, без запуска процесса, загрузки моделей, OCR и профилирования. Столбцы фотографий — медианы пяти замеров. Медиана и P95 вычислены по четырём медианам, P95 ориентировочный.</p>"""
    doc+=f"""<p>Варианты ONNX Runtime {dml['version']} чередовались в случайном порядке. Ускорение рассчитано относительно CPU этой же сборки. Рабочий CPU {stock['version']} измерен отдельно. В режиме --fast-grid при успешной геометрии U-Net не запускается.</p>"""
    def table(headers,rows):
        return '<div><table><tr>'+''.join(f'<th>{escape(s)}</th>' for s in headers)+'</tr>'+''.join('<tr>'+''.join(f'<td>{escape(str(x))}</td>' for x in row)+'</tr>' for row in rows)+'</table></div>'
    def med(rr):
        return np.median(np.array([r['ms'] for r in rr]).reshape(REPEATS,4),axis=0)
    doc+='<p>Серия A — полный перенос моделей. PicoDet на GPU вернул вырожденные рамки, результаты этих вариантов непригодны. Серия B — гибридный PicoDet, где расчёт координат выполняется на CPU. В каждой серии свой контрольный CPU.</p>'
    for kind,title in [('fast','Быстрый режим · --fast-grid'),('normal','Обычный режим')]:
        ref=stock['data'][kind+'/cpu']
        control=np.median(med(dml['data'][kind+'/cpu']))
        rows=[]; details=[]
        for test in runs:
            for key,rr in test['data'].items():
                if not key.startswith(kind+'/'):
                    continue
                label=('A · ' if test is dml else 'B · ')+labels[key.split('/')[1]] if test is not stock else 'Рабочий CPU'
                control=np.median(med(test['data'][kind+'/cpu']))
                values=med(rr)
                bad=0; shifts=[]; routes=0; sums=[]
                for a,b in zip(ref,rr):
                    routes+=int(a['route']!=b['route'])
                    if any(a[k]!=b[k] for k in ('state','rows','cols')) or a['total']['state']!=b['total']['state']:
                        bad+=1
                        continue
                    if a['cells']:
                        shifts.append(np.linalg.norm(np.asarray(a['cells'])-b['cells'],axis=-1).max())
                    if 'amount' in a['total']:
                        sums.append(border_gap(a['total']['amount'],b['total']['amount']))
                speed=f'{control/np.median(values):.2f}×' if test is not stock and not bad else '—'
                rows.append([label,*[f'{x:.1f}' for x in [*values,*np.percentile(values,[50,95])]],speed])
                details.append([label,bad,routes,f'{max(shifts):.2f}' if shifts else '—',f'{max(sums):.2f}' if sums else '—',sum(r['route']=='geometry' for r in rr)])
                print(kind,rows[-1],details[-1])
        doc+=f'<h2>{title}</h2>'+table(['Вычисления',*[f.stem[-8:].replace(".",":") for f in FILES],'Медиана','P95','Ускорение'],rows)
        doc+=table(['Сравнение с рабочим CPU','Расхождения / 20','Смена маршрута / 20','Сетка, px','Итог, px','Без U-Net / 20'],details)
    doc+='<p>Расхождение — изменение числа строк, столбцов, статуса сетки или итога. Для сетки показан максимальный сдвиг соответствующих вершин, для итога — максимальное расстояние от вершины до другого контура в обе стороны при совпадении структуры. Сравнение с CPU не оценивает точность по эталону.</p><h2>Проверка использования GPU</h2><p>Отдельный запуск четырёх фотографий в обычном режиме. Число событий выполнения узлов не равно доле времени.</p>'
    doc+=table(['Модель','DirectML','CPU'],[[p,v.get('DmlExecutionProvider',0),v.get('CPUExecutionProvider',0)] for p,v in dml['profiles'].items()])
    doc+='<details><summary>Все замеры в мс</summary>'+table(['Версия','Режим','Фото','1','2','3','4','5'],[[tag+' '+t['version'],key,f.stem[-8:],*[round(r['ms'],1) for r in rr[i::4]]] for tag,t in zip(('A','B','CPU'),runs) for key,rr in t['data'].items() for i,f in enumerate(FILES)])+'</details>'
    (ROOT/'reports'/'directml_whatsapp.html').write_text(doc+'</html>',encoding='utf8')

if __name__=='__main__' and sys.argv[1]=='report':
    report()
