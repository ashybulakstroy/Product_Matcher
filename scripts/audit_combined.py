from pathlib import Path
import json, hashlib, collections, sys
from decimal import Decimal, InvalidOperation
from App.invoicing import catalog_1c as c, invoice_generation as gen
folder=Path('reports/combined')
folder.mkdir(exist_ok=True)
def read(path):
    return json.loads(path.read_bytes())

def collect():
    jobs={}
    for n in ('18','19'):
        for x in read(Path('reports/project18/replay'+n+'.json')):
            if not x['sample']:
                continue
            d=jobs.setdefault(x['photo'],dict(project=n,job=x['job'],rows=[]))
            d['rows'].append({k:x.get(k) for k in ('a','q','i','price')})
    for d in jobs.values():
        if d['project']=='19':
            original=read(Path('../Prj_19_Grid_Maker/data/output')/d['job']/'receipt.json')
            for x,r in zip(d['rows'],[r for r in original['rows'] if r['kind'] in ('product','service')],strict=True):
                x['price']=r['cells']['price']['text']
    for p in sorted(Path('data/output').glob('*/receipt.json'),key=lambda f:f.stat().st_mtime):
        photo=hashlib.sha256(p.with_name('input.bin').read_bytes()).hexdigest()
        rows=[]
        for r in read(p)['rows']:
            if r['kind']!='product':
                continue
            cells=r['cells']
            try:
                q=Decimal(str(cells['quantity']['text']).replace(',','.'))
                if not q.is_finite(): q=Decimal(0)
            except InvalidOperation:
                q=Decimal(0)
            rows.append(dict(i=str(r['row_id']),a=r.get('name') or cells['name']['text'] or '',q=str(q),price=cells['price']['text']))
        if rows:
            jobs[photo]=dict(project='21',job=p.parent.name,rows=rows)
    return jobs

def run():
    path=folder/'inputs.json'
    if not path.exists():
        path.write_text(json.dumps(collect(),ensure_ascii=False,indent=1),encoding='utf8')
    jobs=read(path)
    results=[]
    with c.catalog_scope('buh_kz_01') as idx:
        print(idx['stock_as_of'],collections.Counter(d['project'] for d in jobs.values()))
        for photo,d in jobs.items():
            items=[dict(row_id=x['i'],source_index=i,source_name=x['a'],quantity=x['q'],name=None,service=False) for i,x in enumerate(d['rows'])]
            gen._fill_draft(items,[dict(price=x['price']) for x in d['rows']],{},[])
            used=collections.Counter()
            for x,y in zip(d['rows'],items,strict=True):
                card=c.catalog_item(y.get('catalog_id')) or {}
                if card:
                    used[card['id']]+=Decimal(x['q'])
                    assert c.sufficient_stock(card,used[card['id']])
                results.append(dict(**x,project=d['project'],job=d['job'],photo=photo,b=y['name'] or '',stock=card.get('stock_quantity',''),cid=card.get('id'),as_of=idx['stock_as_of']))
    with (folder/(sys.argv[1]+'.json')).open('x',encoding='utf8') as out:
        json.dump(results,out,ensure_ascii=False,indent=1,default=str)
    print(len(results))
if __name__=='__main__':
    run()

