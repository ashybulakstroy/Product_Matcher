from benchmark_student import *
from fast_receipt_grid import _strokes,grid,pipeline,_candidate
from fastest_grid import improved
import base64,html
data=json.loads((ROOT/'reports/regression_wa.json').read_text())
tiny=json.loads((T/'tiny_raw38.json').read_text())
refs=stock['data']['fast/cpu'][:4]

def raw(im,tables):
    roi,_=pipeline.area_for_table(im,tables[0])
    x,y,u,v=roi
    crop=im[y:v,x:u]
    gray=cv2.resize(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),(600,round(600*(v-y)/(u-x))))
    ink=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,15,5)
    ink[:,:12]=ink[:,-12:]=0
    vert=_strokes(ink.T.copy()).T
    hor=_strokes(ink)
    hor[vert!=0]=0
    shape=ink.shape
    fit=grid.select_rules(grid.mask_rules(hor!=0,0),grid.mask_rules(vert!=0,1),shape,set())
    if not fit or len(fit[1])!=5:return None
    rows,rails,_,err=fit
    rows,rails=grid.refine(crop,0,shape,rows,rails)
    rows=grid.recover_rows(crop,0,shape,rows,rails)
    r=pipeline.blank_result()
    r.update(roi=roi,route='geometry')
    pipeline._finalize_grid(r,rows,rails,shape,roi,0,err,[])
    r['total_row']=pipeline.total_row(im,r)
    return r

def card(title,im,r,box=None):
    a=im.copy()
    if box is not None:
        x,y,u,v=np.rint(box).astype(int)
        cv2.rectangle(a,(x,y),(u,v),(255,90,0),3)
    if r and r['cells']:
        cv2.polylines(a,np.rint(r['cells']).astype(np.int32),True,(40,185,0),2)
        t=r.get('total_row',r.get('total'))
        if t.get('amount'):cv2.polylines(a,[np.rint(t['amount']).astype(np.int32)],True,(170,0,245),3)
    img=base64.b64encode(cv2.imencode('.jpg',a)[1]).decode()
    return f'<article><b>{title}</b><p>Зелёный — ячейки · розовый — сумма итога · синий — прогноз детектора, если показан. Линии могут перекрываться.</p><img src="data:image/jpeg;base64,{img}"></article>',cv2.resize(a,(225,400))

page='<meta charset=utf-8><style>body{font:16px system-ui;margin:2em}section{display:grid;grid-template-columns:repeat(3,1fr);gap:12px}img{width:100%}p{font-size:13px}</style><h1>WhatsApp · сетки без резерва</h1><p>Штатный PicoDet с резервом служит ориентиром. Второй столбец пропускает предварительные проверки, третий уточняет границы по печатным линиям. НДС отдельно не распознаётся.</p>'
out=[]
preview=[]
for i,(f,a) in enumerate(zip(wa,refs)):
    im=read_image(f)
    page+=f'<h2>{html.escape(f.name)}</h2>'
    for key,title in [('tiny','CNN'),('soft','Дистилляция'),('mobile','MobileNetV3'),('fast','FastestDet')]:
        box=tiny[i][0]['xyxy'] if key=='tiny' else next(d['box'] for d in data if d['file']==f.name and d['key']==key and d['run']==0)
        tables=[dict(xyxy=box,score=1.)]
        audit=dict(start=time.perf_counter())
        accepted=_candidate(im,tables,audit) is not None
        parts=[card('PicoDet · '+str(a['rows'])+' строк',im,a)]
        rec=dict(photo=i+1,key=key,accepted=accepted,reason=audit['decision'])
        for mode,r in [('raw',raw(im,tables)),('adjusted',improved(im,np.array(box))[0])]:
            gap=None
            if r and r['cells'] and len(r['cells'])==len(a['cells']):
                gap=round(float(np.linalg.norm(np.array(r['cells'])-a['cells'],axis=-1).max()),2)
            rec[mode]=[r and r.get('row_count'),gap,r and r['total_row']['state'],r and r['state']]
            label='Без фильтра' if mode=='raw' else 'С уточнением'
            label+=' · '+(str(r['row_count'])+' строк' if r and r['cells'] else 'нет сетки')
            if gap is not None:label+=f' · Δ до {gap} px'
            parts.append(card(title+' · '+label,im,r,box))
        page+=f'<h3>{title} · {audit["decision"]}</h3><section>'+''.join(c for c,p in parts)+'</section>'
        out.append(rec)
        print(i+1,key,audit['decision'],rec['raw'][:2],rec['adjusted'][:2])
        if key in ('tiny','soft'):preview.append(np.hstack([p for c,p in parts]))
(ROOT/'reports/raw_grid.html').write_text(page,encoding='utf8')
(ROOT/'reports/raw_grid.json').write_text(json.dumps(out,indent=2))
print(T)
cv2.imwrite(str(T/'raw_preview38.jpg'),np.vstack([np.hstack(preview[k:k+2]) for k in range(0,8,2)]))
