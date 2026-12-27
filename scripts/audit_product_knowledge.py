"""Audit the deployed knowledge against source exports and actual name recognition."""
import sys, json, re, csv
from pathlib import Path
from collections import Counter, defaultdict
import openpyxl

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from App.invoicing import product_knowledge as pk, category_index as ci

def norm(s):
    return ' '.join(str(s or '').casefold().replace('ё','е').split())

v=pk.version()
d=pk.load(v)
ts=pk.FILE.parents[1]/'torgsoft_ref'
types={t['type_id']:t for t in d['types']}
issues=defaultdict(list)
products=d['products']
cards={x['GoodID']:x for x in products if x.get('GoodID')}
with (ts/'TSGoods-Rinok.csv').open(encoding='utf-8-sig',newline='') as f:
    src=list(csv.DictReader(f,delimiter=';'))
for row in src:
    item=cards.get(row['GoodID'],{})
    for field in ['GoodName','Articul','Barcode','GoodTypeFull','Description','ShortName','Color','Material','Pack','PackSize','TheSize']:
        if row[field].strip()!=item.get(field,''):
            issues['csv_difference'].append([row['GoodID'],field])
names={norm(x['GoodName']) for x in products}
excel=set()
for f in ts.glob('*.xlsx'):
    wb=openpyxl.load_workbook(f,read_only=True,data_only=True)
    excel.update(norm(r[0]) for r in wb.active.iter_rows(min_row=2,values_only=True) if norm(r[0]))
    wb.close()
issues['missing_excel_names']=sorted(excel-names)
trusted={r[1] for r in ci._load(str(ci.CLASSIFIED_FILE),0,0).values() if r}
for t in types.values():
    tid=t['type_id']
    if any('\x08' in s for s in t['patterns']+t['aliases']):issues['control_chars'].append(tid)
    for pattern in t['patterns']:
        try:re.compile(pattern)
        except re.error:issues['bad_regex'].append([tid,pattern])
    if t.get('ai_category_path') and tuple(t['ai_category_path']) not in trusted:issues['untrusted_path'].append(tid)
    if not t.get('definition'):issues['missing_definition'].append([tid,t['canonical_term']])
    if 'Тип «' in t.get('definition',''):issues['template_definition'].append(tid)
    if not t.get('ai_category_path'):issues['no_1c_path'].append(tid)
for x in d['resolved']:
    if x['type_id'] not in types:issues['dangling_reference'].append(x['name'])
recognized=Counter()
for item in products:
    name=item['GoodName']
    tid=item.get('candidate_type_id')
    if tid and tid not in types:issues['dangling_reference'].append(name)
    info=pk._describe(name,v)
    if info:recognized[info[0]]+=1
    if not info:issues['unrecognized'].append(name)
    if tid and not info:issues['assigned_but_unrecognized'].append([name,tid])
    if tid and info and info[0]!=tid:
        issues['different_type_review'].append([name,tid,info[0]])
    if not tid:issues['no_candidate'].append(name)
summary=dict(types=len(types),products=len(products),csv_rows=len(src),csv_cards=len(cards),excel_names=len(excel),
             recognized=sum(recognized.values()),distinct_types_recognized=len(recognized),
             duplicate_ids=len(d['types'])-len(types),issues={k:len(v) for k,v in issues.items()})
out=root/'reports'/'product_knowledge_audit.json'
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(dict(summary=summary,details=issues),ensure_ascii=False,indent=2)+'\n','utf8')
print(summary)
print(issues['different_type_review'][:5])
