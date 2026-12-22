"""Evaluate frame caps with cached receipt ROIs; NOT an end-to-end latency test."""
import base64
import collections
import html
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parent.parent
sys.path[:0]=[str(ROOT),str(ROOT/'scripts'),str(ROOT/'App'/'grid')]
from receipt_roi_validator import ReceiptValidator
from App.geometry.autogrid_gridrefine_v3.fitter import fit_grid
from virtual_frame_boundary import frame_hints,add_virtual_caps

TEMP=Path(os.environ['TEMP'])/'grid_virtual_boundary'
JSON=ROOT/'reports/виртуальная_граница_данные.json'
HTML=ROOT/'reports/виртуальная_граница_чека.html'
def ms(t):return (time.perf_counter()-t)*1000

def main():
 TEMP.mkdir(exist_ok=True);cv2.setNumThreads(4)
 inv=json.loads((ROOT/'data/dataset_inventory.json').read_text(encoding='utf8'))['images']
 priors={x['index']:x for x in json.loads((ROOT/'reports/каскад_край_бумаги_данные.json').read_text(encoding='utf8'))['results']}
 det=ReceiptValidator(threads=4);warm=np.full((240,180,3),255,np.uint8);det.table(warm)
 try:fit_grid(warm,[0,0,180,240])
 except Exception:pass
 output={'setup':{'paper_roi':'cached previous experiment, not newly detected; paper latency excluded','runs_per_photo':1,'warmup':'synthetic only',
                   'warning':'virtual caps are hypotheses, not printed lines; no end-to-end grid validation or hard deadline'},'images':[]}
 for i in range(54):
  x=inv[i];t=time.perf_counter();im=cv2.imdecode(np.fromfile(str(ROOT/x['path']),np.uint8),1);read=ms(t);h,w=im.shape[:2]
  begin=time.perf_counter();t=time.perf_counter();boxes=det.table(im);pico=ms(t);t=time.perf_counter()
  paper=priors[i]['paper_roi'];record={'index':i,'paper_roi':paper,'paper_source':'cached previous run','boxes':boxes,'read_ms':read,'caps':[],'reasons':[]}
  overlay=im.copy();fitms=0;capsms=0
  if len(boxes)==1:
   b=boxes[0]['xyxy'];pad=max(26,round(.04*(b[2]-b[0])));roi=[max(0,math.floor(b[0]-pad)),max(0,math.floor(b[1]-pad)),min(w,math.ceil(b[2]+pad)),min(h,math.ceil(b[3]+pad))]
   try:
    fit=fit_grid(im,roi,relaxed_horizontal_support=False,anchor_right=False);fitms=ms(t);overlay=fit.get('overlay',overlay)
    t=time.perf_counter();hints=frame_hints(paper,b,(w,h));modified,caps,reasons=add_virtual_caps(fit,hints,(w,h));capsms=ms(t)
    record.update(roi=roi,hints=hints,caps=caps,reasons=reasons,fit_status=fit['status'],
                  before_h=fit['horizontal_boundaries'],before_v=fit['vertical_boundaries'],
                  after_h=modified['horizontal_boundaries'],after_v=modified['vertical_boundaries'])
    for cap in caps:
     if cap['axis']=='v' and fit['h_positions']:
      cv2.line(overlay,(cap['coordinate'],max(0,fit['h_positions'][0])),(cap['coordinate'],min(h-1,fit['h_positions'][-1])),(255,0,255),4)
     elif cap['axis']=='h' and fit['v_positions']:
      cv2.line(overlay,(max(0,fit['v_positions'][0]),cap['coordinate']),(min(w-1,fit['v_positions'][-1]),cap['coordinate']),(255,0,255),4)
    cv2.rectangle(overlay,(roi[0],roi[1]),(roi[2],roi[3]),(0,165,255),max(2,w//400))
   except Exception as e:record['reasons']=['exception_'+type(e).__name__]
  else:record['reasons']=['table_not_found' if not boxes else 'multiple_tables']
  record['timings_ms']={'picodet':pico,'fit':fitms,'virtual_cap':capsms,'partial_total':ms(begin)}
  output['images'].append(record);cv2.imencode('.jpg',overlay,[cv2.IMWRITE_JPEG_QUALITY,84])[1].tofile(str(TEMP/f'{i}.jpg'))
  JSON.write_text(json.dumps(output,ensure_ascii=False,indent=2),encoding='utf8')
  print(i,'hints',record.get('hints'), 'caps',len(record['caps']), 'reasons',record['reasons'],flush=True)
 build_report(output)

def build_report(output):
 a=[x for x in output['images'] if x['index']!=37]; caps=[x for x in a if x['caps']]; hints=[x for x in a if any(x.get('hints',{}).values())]
 times=[x['timings_ms']['partial_total'] for x in a]; ct=[x['timings_ms']['virtual_cap'] for x in a if x['timings_ms']['virtual_cap']]
 esc=lambda x:html.escape(str(x))
 order=sorted(output['images'],key=lambda x:(0 if x['caps'] else 1 if any(x.get('hints',{}).values()) else 2,x['index']))
 cards=[]
 for x in order:
  i=x['index'];img=base64.b64encode((TEMP/f'{i}.jpg').read_bytes()).decode('ascii')
  note=''
  if i==10:note='<p class="warn">Слева часть таблицы за пределами кадра. Фиолетовая линия — граница видимой части, а не восстановленная печатная линия.</p>'
  if i==17:note='<p class="warn">Справа часть таблицы обрезана. Автоматическое добавление может быть отклонено из-за неоднозначного числа найденных вертикальных линий.</p>'
  cards.append(f'''<article><h3>№{i} · виртуальных границ: {len(x['caps'])}</h3>{note}<div class="case"><div><img loading="lazy" src="data:image/jpeg;base64,{img}" alt="Фото {i}"><p><span class="orange">■</span> PicoDet_layout_1x_table: ROI с запасом. <span class="blue">■</span> AutoGrid GridRefine V3: построенные линии. <span class="purple">■</span> virtual_frame_boundary: предполагаемая граница видимой части кадра, не печатная линия; может перекрываться рамкой.</p></div><div><p>Стороны-подсказки: {esc(x.get('hints','—'))}; добавлено: {esc(x['caps'])}; причины неприменения: {esc(x['reasons'])}.</p><p>Линий до/после: горизонтальных {esc(x.get('before_h','—'))}/{esc(x.get('after_h','—'))}, вертикальных {esc(x.get('before_v','—'))}/{esc(x.get('after_v','—'))}. ROI чека (из предыдущего запуска): {esc(x['paper_roi'])}.</p><p>Частичное время: PicoDet {x['timings_ms']['picodet']:.1f} мс, fit {x['timings_ms']['fit']:.1f} мс, виртуальная граница {x['timings_ms']['virtual_cap']:.3f} мс, всего {x['timings_ms']['partial_total']:.1f} мс. Поиск ROI чека, проверка сетки и OCR не входят.</p><details><summary>Данные</summary><pre>{esc(json.dumps(x,ensure_ascii=False,indent=2))}</pre></details></div></div></article>''')
 doc=f'''<!doctype html><html lang="ru"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Виртуальная граница кадра</title><style>body{{font:16px/1.5 system-ui;background:#f4f6f9;color:#182334;margin:0}}main{{max-width:1400px;margin:auto;padding:24px}}article,section{{background:#fff;border:1px solid #d9e0e9;border-radius:10px;padding:18px;margin:16px 0}}.case{{display:grid;grid-template-columns:1fr 1fr;gap:18px}}img{{max-width:100%;max-height:1100px}}.orange{{color:#ef9100}}.blue{{color:#0078ff}}.purple{{color:#d000d0}}.warn{{background:#fff0d2;padding:10px}}pre{{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}}@media(max-width:760px){{.case{{grid-template-columns:1fr}}}}</style></head><body><main><h1>Предполагаемая граница сетки на краю кадра</h1><section><h2>Результат</h2><p>Среди 53 файлов подсказка сработала на {len(hints)}, виртуальная граница добавлена на {len(caps)}: {esc([x['index'] for x in caps])}. Это кандидаты, а не подтверждённые точные сетки.</p><p>Медиана частичного времени PicoDet + fit + виртуальная граница {statistics.median(times):.1f} мс, максимум {max(times):.1f} мс; медиана операции виртуальной границы {statistics.median(ct):.3f} мс. <b>Это не общая скорость обработки:</b> поиск ROI чека взят из сохранённого предыдущего запуска и его время исключено; аудит и загрузка модели тоже исключены. Лимит 300 мс не проверен.</p><p>Правило: ROI чека и детектор таблицы должны оба достигать одной стороны кадра (допуск 2 px). Для вертикального закрытия требуется ровно четыре найденные линии и одна сторона; при двух сторонах, ином количестве или отсутствии кривых возвращается неоднозначность. Горизонтальная граница — только предположение, если таблица и чек доходят до верхней или нижней стороны. Во всех случаях невидимое содержимое и положение настоящей линии за пределами изображения неизвестны.</p><p>Изображение ROI чека — сохранённый результат предыдущего опыта, который может ошибаться; условие касания зависит от его качества. Одна попытка на файл и синтетический прогрев; CPU, четыре потока, Python 3.14. Пустой контроль №37 исключён из статистики. №21 и №33 — один снимок в разных кодировках. Логика сетки — локальная копия проекта №18, исходный проект не менялся. Эксперимент не интегрирован в приложение.</p></section>{''.join(cards)}</main></body></html>'''
 HTML.write_text(doc,encoding='utf8')
 print('report',HTML,'hints',len(hints),'caps',len(caps),'median_ms',statistics.median(times))

if __name__=='__main__':main()
