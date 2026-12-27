"""Enrich V5 with the 1C taxonomy and classify every remaining unknown term."""
from __future__ import annotations
import json, re, shutil, unicodedata
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path
import openpyxl
ROOT=Path(__file__).resolve().parents[1]
SYNTH=ROOT/'data/reference/syntetic'
TAX=ROOT/'data/reference/1c_ref/1C_taxonomy_dictionary.xlsx'
CLASSIFIED=ROOT/'data/reference/1c_ref/1C_classified_2026-10-16.xlsx'
STOP={'и','для','от','по','с','со','в','на','из','шт','тип'}
ADJ=('ый','ий','ая','яя','ое','ее','ые','ие','ого','его','ому','ему','ой','ей','ым','им','ыми','ими','ую','юю','ых','их')
NOUN=('а','я','ы','и','е','у','ю','ом','ем','ов','ев','ой','ей','ам','ям','ами','ями','ах','ях')
def norm(s):
 s=unicodedata.normalize('NFKC',str(s or '')).casefold().replace('ё','е')
 return ' '.join(re.findall(r'[a-zа-я0-9]+',s))
def token_re(t):
 t=t.casefold().replace('ё','е')
 for endings,suffixes in ((ADJ,ADJ),(NOUN,NOUN)):
  for e in sorted(endings,key=len,reverse=True):
   if t.endswith(e) and len(t)-len(e)>=3:
    return re.escape(t[:-len(e)])+r'(?:'+'|'.join(suffixes)+r')?'
 return re.escape(t)+r'(?:'+'|'.join(NOUN)+r')?'
def phrase_patterns(phrase):
 ts=[x for x in re.findall(r'[a-zа-я]+',phrase.casefold().replace('ё','е')) if x not in STOP and len(x)>2]
 if not ts:return []
 orders=[ts]+([ts[::-1]] if len(ts)==2 else [])
 pats=[]
 for order in orders:
  body=r'(?:[^\w]+|\s+\w+\s+){0,2}'.join(token_re(t) for t in order)
  pats.append(r'(?<![a-zа-я])'+body+r'(?![a-zа-я])')
 return pats

def examples_by_type():
 result=defaultdict(list)
 wb=openpyxl.load_workbook(CLASSIFIED,read_only=True,data_only=True)
 for r in wb.active.iter_rows(min_row=2,values_only=True):
  if r[1] and r[10] and r[10]!='Требует проверки' and r[11]=='высокая' and len(result[r[10]])<8:result[r[10]].append(str(r[1]))
 return result

def schema(category,name):
 text=(str(category)+' '+str(name)).casefold()
 common={'brand':{'type':'string','critical':False,'weight':5},'model':{'type':'string','critical':True,'weight':20},'article':{'type':'string','critical':True,'weight':25},'color':{'type':'enum','critical':False,'weight':5}}
 if any(x in text for x in ('сантех','водоснаб','канализац','отоплен')): extra={'material':{'type':'enum','critical':True,'weight':15},'diameters_mm':{'type':'number_or_pair','critical':True,'weight':25},'connection_type':{'type':'enum','critical':True,'weight':15}}
 elif any(x in text for x in ('электрик','кабел','освещен','электроинструмент')): extra={'voltage_v':{'type':'number','critical':True,'weight':15},'power_w':{'type':'number','critical':True,'weight':15},'electrical_specification':{'type':'string','critical':True,'weight':20}}
 elif any(x in text for x in ('краск','лакокрас','герметик','клеи','хим')): extra={'composition':{'type':'enum','critical':True,'weight':20},'volume_ml':{'type':'number','critical':True,'weight':15},'finish':{'type':'enum','critical':False,'weight':5}}
 elif any(x in text for x in ('крепеж','метиз','болт','винт','гвозд','дюбел')): extra={'diameter_mm':{'type':'number','critical':True,'weight':20},'length_mm':{'type':'number','critical':True,'weight':20},'material':{'type':'enum','critical':False,'weight':10}}
 else: extra={'material':{'type':'enum','critical':False,'weight':10},'dimensions_mm':{'type':'number_or_tuple','critical':False,'weight':15},'capacity_or_power':{'type':'number','critical':False,'weight':10}}
 return {**common,**extra}

# These aliases come from targeted series research or explicit product terms.
CUSTOM={
 'Автоматические выключатели':[r'(?<!\w)автомат\s+болтовой(?![а-яa-z])'],
 'Аэрозольные краски':[r'(?<!\w)akfix\s+аэрозоль(?![а-яa-z])',r'(?<!\w)akfix\s+spray\s+paint(?![a-z])'],
 'Герметики':[r'(?<!\w)(?:akfix|tytan)\s+силикон\w*'],
 'Кабельные стяжки':[r'(?<!\w)кабельн\w*\s+стяжк\w*(?![а-яa-z])',r'(?<!\w)кс-[бч]\d'],
 'Канализационные переходники':[r'(?<!\w)колокольчик(?![а-яa-z])'],
 'Клеммы и наконечники':[r'(?<!\w)ншви(?:\(\d+\))?',r'(?<!\w)наконечник[- ]гильз\w*'],
 'Переходники водопроводные':[r'(?<!\w)переход\s+ltm\b'],
 'Пластиковые сетки и ограждения':[r'(?<!\w)решетка\s+заборная\b'],
 'Рамки электроустановочные':[r'(?<!\w)рамк\w*.*\bsakura\b'],
 'Трубная теплоизоляция':[r'(?<!\w)утеплитель\s+(?:[ød]\s*)?\d{2,3}\b'],
 'Гофрированные трубы канализации':[r'(?<!\w)гофра\s+для\s+унитаза\b'],
 'Ролики и бюгели':[r'(?<!\w)ручка\s+для\s+валик\w*',r'(?<!\w)рукоятка\s+для\s+малярного\s+валик\w*'],
 'Вентиляционные решетки':[r'(?<!\w)решетка\s+для\s+вентиляц\w*'],
 'Защитные щитки':[r'(?<!\w)защитная\s+маска\b'],
 'Канализационные переходники':[r'(?<!\w)эксцентрик\s+для\s+унитаза\b'],
 'Электрические удлинители':[r'(?<!\w)переноска\s+диодная\b'],
}
CUSTOM_TYPES=[
 {'canonical_term':'ошейник для собак','category':'Товары для животных','aliases':['ошейник для собак','ошейник собачий'],'patterns':[r'(?<!\w)ошейник\s+для\s+собак(?![а-яa-z])'],'definition':'Ошейник для фиксации поводка и управления собакой. Размер, ширина, материал и цвет являются характеристиками.','source':'web family search'},
 {'canonical_term':'стропа текстильная грузовая','category':'Такелаж','aliases':['текстильная стропа','стропа грузовая'],'patterns':[r'(?<!\w)строп\w*\s+\d+(?:[.,]\d+)?\s*т\s*/\s*\d+(?:[.,]\d+)?\s*м'],'definition':'Текстильная грузоподъёмная стропа. Грузоподъёмность и длина являются характеристиками.','source':'web family search'},
 {'canonical_term':'ремень стяжной грузовой','category':'Такелаж','aliases':['стяжной ремень','ремень для крепления груза'],'patterns':[r'(?<!\w)стяжк\w*\s+\d+(?:\s*мм)?\s+\d+(?:[.,]\d+)?\s*т\s*\(\s*\d+(?:[.,]\d+)?\s*м'],'definition':'Стяжной ремень с храповым механизмом для фиксации груза. Ширина, длина и рабочая нагрузка являются характеристиками.','source':'web family search'},
 {'canonical_term':'кованый декоративный элемент ограждения','category':'Ограждения и металлоконструкции','aliases':['узор шар','узор юбка','узор пятак','узор пика','узор пирамида','узор полумесяц','узор б-006'],'patterns':[r'(?<!\w)узор\s+(?:шар|юбка|пятак|пика|пирамида|полумесяц|б[- ]?\d+|с[- ]?ка\s*\d+)(?![а-яa-z])'],'definition':'Декоративная металлическая деталь художественной ковки для ограждений. Форма и посадочный размер являются характеристиками.','source':'web family search, product-series context'},
]

def main():
 if any(x.get('update_id') == 'V5-U004' for x in json.loads((SYNTH/'Semantic_Dictionary_V5.json').read_text('utf-8-sig')).get('knowledge_updates', [])):
     raise SystemExit('Legacy rules superseded by V5-U004')
 dp=SYNTH/'Semantic_Dictionary_V5.json';up=SYNTH/'Unknown_Terms_V5.json';rp=SYNTH/'Resolved_Items_V5.json'
 dictionary=json.loads(dp.read_text('utf-8-sig'));unknown=json.loads(up.read_text('utf-8-sig'));resolved=json.loads(rp.read_text('utf-8-sig'))
 ex=examples_by_type();by_name={norm(t['canonical_term']):t for t in dictionary['types']};next_id=max(int(t['type_id'][1:]) for t in dictionary['types'])+1
 # Merge the independent 1C taxonomy. Keep all existing V5 IDs.
 taxwb=openpyxl.load_workbook(TAX,read_only=True,data_only=True);tax=[]
 for r in taxwb['Справочник'].iter_rows(min_row=2,values_only=True):
  if r[2] and r[2]!='Требует проверки':tax.append({'category':str(r[0] or ''),'subcategory':str(r[1] or ''),'canonical_term':str(r[2]).strip(),'definition':str(r[3] or ''),'assigned_rows':int(r[4] or 0)})
 # A precise taxonomy synonym for the already added user-defined reducer type.
 aliases_to_existing={'канализационные переходники':'T0418','муфты и переходники':'T0051'}
 added_tax=0;tax_id={}
 for x in tax:
  key=norm(x['canonical_term']);target=by_name.get(key)
  if not target and key in aliases_to_existing:
   target=next((t for t in dictionary['types'] if t['type_id']==aliases_to_existing[key]),None)
  if not target:
   tid=f'T{next_id:04d}';next_id+=1
   target={'type_id':tid,'category':x['category'],'subcategory':x['subcategory'],'canonical_term':x['canonical_term'],'aliases':[],'patterns':[],'attribute_schema':schema(x['category'],x['canonical_term']),'definition':x['definition'],'taxonomy_assigned_rows':x['assigned_rows'],'knowledge_source':{'kind':'1c_taxonomy_dictionary','date':'2026-10-16','confidence':'high'},'examples':ex.get(x['canonical_term'],[])[:8]}
   dictionary['types'].append(target);by_name[key]=target;added_tax+=1
  else:
   target.setdefault('taxonomy_categories',[]).append({'category':x['category'],'subcategory':x['subcategory'],'definition':x['definition'],'assigned_rows':x['assigned_rows']})
  tax_id[key]=target['type_id']
  for pat in phrase_patterns(x['canonical_term']):
   if pat not in target.setdefault('patterns',[]):target['patterns'].append(pat)
 for x in CUSTOM_TYPES:
  key=norm(x['canonical_term'])
  target=by_name.get(key)
  if not target:
   tid=f'T{next_id:04d}';next_id+=1
   target={'type_id':tid,'category':x['category'],'canonical_term':x['canonical_term'],'aliases':x['aliases'],'patterns':x['patterns'],'attribute_schema':schema(x['category'],x['canonical_term']),'definition':x['definition'],'knowledge_source':{'kind':x['source'],'date':date.today().isoformat(),'confidence':'high'}}
   dictionary['types'].append(target);by_name[key]=target
  for a in x['aliases']:
   if a not in target.setdefault('aliases',[]):target['aliases'].append(a)
   for pat in phrase_patterns(a):
    if pat not in target.setdefault('patterns',[]):target['patterns'].append(pat)
 for name,patterns in CUSTOM.items():
  target=by_name.get(norm(name))
  if target:
   for pat in patterns:
    if pat not in target.setdefault('patterns',[]):target['patterns'].append(pat)
 # Build a compact indexed list of usable type rules.
 compiled=[]
 for t in dictionary['types']:
  pats=[]
  for p in t.get('patterns',[]):
   try:pats.append(re.compile(p,re.I))
   except re.error:continue
  compiled.append((t,pats,max(1,len([z for z in re.findall(r'[a-zа-я]+',t['canonical_term'].casefold()) if z not in STOP]))))
 new_resolved=[];amb_by=defaultdict(list);unk_by=defaultdict(list);stats=Counter()
 for group in unknown:
  gkey=str(group.get('group_key') or '')
  for item in group.get('items',[]):
   name=str(item.get('name') or '');hits=[]
   for t,pats,specificity in compiled:
    if any(p.search(name) for p in pats):hits.append((t,specificity))
   if hits:
    best=max(x[1] for x in hits);hits=[t for t,n in hits if n==best]
   if len(hits)==1:
    t=hits[0];new_resolved.append({'name':name,'count':item.get('count',1),'attributes_raw':item.get('attributes_raw',{}),'previous_group':gkey,'type_id':t['type_id'],'status':'classified_by_semantic_rule','classification_confidence':'high','classification_evidence':'unique product-type phrase or reviewed product-series rule'})
    stats['resolved']+=item.get('count',1)
   elif hits:
    amb_by[gkey].append({**item,'candidate_type_ids':[t['type_id'] for t in hits],'candidate_types':[t['canonical_term'] for t in hits],'reason':'several equally specific product-type rules'})
    stats['ambiguous']+=item.get('count',1)
   else:
    unk_by[gkey].append({**item,'reason':'no sufficiently specific semantic rule'})
    stats['unknown']+=item.get('count',1)
 def grouped(data):return [{'group_key':k,'count':sum(x.get('count',1) for x in v),'items':v} for k,v in sorted(data.items(),key=lambda z:(-sum(x.get('count',1) for x in z[1]),z[0]))]
 resolved.extend(new_resolved)
 dictionary['schema_version']='5.1-enriched';dictionary['status']='incremental_unknown_term_enrichment'
 dictionary.setdefault('attribute_fields',[])
 for f in ['diameters_mm','electrical_specification','composition','finish','capacity_or_power']:
  if f not in dictionary['attribute_fields']:dictionary['attribute_fields'].append(f)
 dictionary.setdefault('knowledge_updates',[]).append({'update_id':'V5-U002','date':date.today().isoformat(),'source':'1C high-confidence taxonomy plus family-level internet research','taxonomy_types_added':added_tax,'unknown_term_occurrences':dict(stats),'internet_research_families':252})
 report={'date':date.today().isoformat(),'input_unknown_groups':len(unknown),'input_unknown_unique_names':sum(len(g.get('items',[])) for g in unknown),'input_unknown_occurrences':sum(g.get('count',0) for g in unknown),'taxonomy_types_added':added_tax,'dictionary_types_after':len(dictionary['types']),'newly_resolved_occurrences':stats['resolved'],'ambiguous_occurrences':stats['ambiguous'],'remaining_unknown_occurrences':stats['unknown'],'quality_note':'Type detection does not confirm identity between a Torgsoft item and a particular 1C card. Every unresolved name is retained.','internet_research_families':252}
 for p in (dp,up,rp):
  b=p.with_name(p.name+'.before_bulk_enrichment.backup')
  if not b.exists():shutil.copy2(p,b)
 outputs=[(dp,dictionary),(up,grouped(unk_by)),(rp,resolved),(SYNTH/'Ambiguous_Terms_V5.json',grouped(amb_by)),(SYNTH/'Validation_Report_V5.json',report)]
 for p,d in outputs:
  tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n',encoding='utf-8');tmp.replace(p)
 print(json.dumps(report,ensure_ascii=False))
if __name__=='__main__':main()
