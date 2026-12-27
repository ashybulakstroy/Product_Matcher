"""Apply a small reviewed subset of saved web research to the V5 unknown list."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SYN = ROOT / 'data/reference/syntetic'
DP = SYN / 'Semantic_Dictionary_V5.json'
UP = SYN / 'Unknown_Terms_V5.json'
RP = SYN / 'Resolved_Items_V5.json'

def main():
    if any(x.get('update_id') == 'V5-U004' for x in json.loads(DP.read_text('utf-8-sig')).get('knowledge_updates', [])):
        raise SystemExit('Legacy rules superseded by V5-U004')
    d = json.loads(DP.read_text(encoding='utf-8-sig'))
    u = json.loads(UP.read_text(encoding='utf-8-sig'))
    r = json.loads(RP.read_text(encoding='utf-8-sig'))
    definitions = {
        'ошейник для собак': ('Товары для животных', 'Ошейник для фиксации поводка и управления собакой. Размер, ширина, материал и цвет являются характеристиками.', ['ошейник для собак', 'ошейник собачий'], [r'(?<!\w)ошейник\s+для\s+собак(?![а-яa-z])']),
        'стропа текстильная грузовая': ('Такелаж', 'Текстильная грузоподъёмная стропа. Грузоподъёмность и длина являются характеристиками.', ['текстильная стропа', 'стропа грузовая'], [r'(?<!\w)строп\w*\s+\d+(?:[.,]\d+)?\s*т\s*/\s*\d+(?:[.,]\]\d+)?\s*м']),
        'ремень стяжной грузовой': ('Такелаж', 'Стяжной ремень с храповым механизмом для фиксации груза. Ширина, длина и рабочая нагрузка являются характеристиками.', ['стяжной ремень', 'ремень для крепления груза'], [r'(?<!\w)стяжк\w*\s+\d+(?:\s*мм)?\s+\d+(?:[.,]\d+)?\s*т\s*\(\s*\d+(?:[.,]\d+)?\s*м']),
        'держатель наждачной бумаги': ('Абразивный инструмент', 'Ручной держатель с зажимами для фиксации наждачной бумаги при шлифовании плоских поверхностей. Габариты являются характеристиками.', ['держатель для наждачной бумаги', 'держак для наждачной бумаги'], [r'(?<!\w)(?:держатель|держак)\s+для\s+наждачн\w*\s+бумаг\w*']),
    }
    by_name = {t['canonical_term'].casefold(): t for t in d['types']}
    next_id = max(int(t['type_id'][1:]) for t in d['types']) + 1
    ids = {}
    for name, (category, definition, aliases, patterns) in definitions.items():
        t = by_name.get(name)
        if not t:
            t = {'type_id': f'T{next_id:04d}', 'category': category, 'canonical_term': name,
                 'aliases': aliases, 'patterns': patterns,
                 'attribute_schema': {'brand': {'type':'string','critical':False,'weight':5}, 'model': {'type':'string','critical':True,'weight':20}, 'dimensions_mm': {'type':'number_or_tuple','critical':False,'weight':15}, 'material': {'type':'enum','critical':False,'weight':10}},
                 'definition': definition, 'knowledge_source': {'kind':'reviewed_saved_web_research','date':'2026-12-23','confidence':'high'}}
            next_id += 1
            d['types'].append(t)
            by_name[name] = t
        ids[name] = t['type_id']
    rules = [
        ('ошейник для собак', ids['ошейник для собак'], lambda n: 'ошейник' in n.casefold() and ('собак' in n.casefold() or 'собач' in n.casefold())),
        ('стропа enock', ids['стропа текстильная грузовая'], lambda n: 'строп' in n.casefold() and 'enock' in n.casefold()),
        ('стяжка', ids['ремень стяжной грузовой'], lambda n: 'стяж' in n.casefold() and ('т' in n.casefold() or 'груз' in n.casefold())),
        ('держак для', ids['держатель наждачной бумаги'], lambda n: ('держак' in n.casefold() or 'держатель' in n.casefold()) and 'наждач' in n.casefold()),
    ]
    remaining=[]
    moved=0
    for group in u:
        kept=[]
        for item in group.get('items', []):
            found=next(((label, tid) for label,tid,test in rules if test(item['name'])),None)
            if not found:
                kept.append(item); continue
            label,tid=found
            r.append({'name':item['name'],'count':item.get('count',1),'attributes_raw':item.get('attributes_raw',{}),'previous_group':group.get('group_key'), 'type_id':tid,'status':'classified_by_reviewed_web_research','classification_confidence':'high','classification_evidence':f'Saved web research family: {label}'})
            moved += item.get('count',1)
        if kept:
            remaining.append({'group_key':group.get('group_key',''),'count':sum(x.get('count',1) for x in kept),'items':kept})
    d['knowledge_updates'].append({'update_id':'V5-U003','date':'2026-12-23','source':'reviewed saved web research excerpts; no external links stored','reviewed_families':['dog collars','ENOCK textile lifting slings','cargo ratchet tie-down straps','manual sandpaper holders'],'resolved_occurrences':moved})
    for path, obj in ((DP,d),(UP,remaining),(RP,r)):
        tmp=path.with_suffix(path.suffix+'.tmp')
        tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
        tmp.replace(path)
    print(json.dumps({'web_research_resolved_occurrences':moved,'remaining_unknown_groups':len(remaining),'remaining_unknown_occurrences':sum(g['count'] for g in remaining),'dictionary_types':len(d['types'])},ensure_ascii=False))

if __name__=='__main__': main()
