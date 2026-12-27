"""One-time CSV enrichment of V5 and source-preserving V6 inventory."""
import csv, json, re, shutil, sys
from collections import defaultdict, Counter
from pathlib import Path
import openpyxl

ROOT = Path(__file__).resolve().parents[1] / 'data/reference'
DIR = ROOT / 'syntetic'
BACKUPS = ROOT / 'syntetic_archive' / '2026-12-24'
TS = ROOT / 'torgsoft_ref'
SOURCE = TS / 'TSGoods-Rinok.csv'
UPDATE = 'V5-TS-RINOK-01'

def key(s):
    return ' '.join(str(s or '').casefold().replace('ё','е').split())

def load(name):
    return json.loads((DIR / (name + '.json')).read_text('utf-8-sig'))

def category(row):
    raw = row['GoodTypeFull'].strip()
    last = row['GoodTypeName'].strip()
    if last and raw.endswith(last):
        raw = raw[:-len(last)].rstrip(', ')
    else:
        return []
    return [p.strip() for p in raw.split(',') if p.strip()]

# Both the path and the product phrase must agree. Never copy a folder's brand.
rules = []
def rule(folder, pattern, term, definition='', critical=''):
    rules.append((key(folder), re.compile(pattern), term, definition, critical.split()))

rule('панель светодиодная заря',r'^матрешка ', 'T0598')
rule('светодиодные светильники',r'^(suga|artos|nar-)', 'T1065')
rule('дверные ручки',r'^ручка ', 'T0187')
rule('механизмы',r'^(?:\w+ )?механизм\b|^kale .*механизм', 'механизм дверного замка',
     'Часть дверного замка. Проверять конструкцию, размеры и назначение двери. Не считать автоматически цилиндром.', 'model dimensions mechanism')
rule('стопор',r'^стопор ', 'дверной стопор','Ограничивает ход двери. Для замены сверить способ установки.', 'mounting model')
rule('цифры на дверь',r'^цифра', 'дверная цифра','Знак номера двери.', 'digit mounting')
rule('замки межкомнатные',r'поворотной ручкой','замок с поворотной ручкой','Запорный механизм межкомнатной двери с поворотной ручкой.', 'dimensions mechanism')
rule('краны/водорез',r'^водорез ', 'T0055')
rule('фитинги металлические',r'^кольцо (ltm|желтое) ø','кольцо металлическое сантехническое',
     'Кольцевой металлический фитинг. Размеры и вид соединения проверяются отдельно. Назначение резьбы по цвету не определяется.', 'diameters connection_type')
rule('фитинги металлические/аварийная группа',r'^аварийная группа','группа безопасности сантехническая','Защитный сантехнический узел. Требует уточнения системы и давления.', 'system pressure connection_type')
rule('колбы/картриджи',r'^колба ', 'T1029')
rule('подмотка',r'^(loctite \d+ m|rhino подмотка|tangit uni-lock|ракета нитка|подмотка нить)', 'нить уплотнительная сантехническая','Подмотка для герметизации резьбовых соединений.', 'length application')
rule('все для газа/сигнализатор',r'^сигнализатор ', 'T1366')
rule('аэразольная краска в баллончиках',r'^аэрозоль \d+ alvan','T0552')
rule('расходники для шлифования/башмак',r'^башмак ø','шлифовальный башмак','Опорная оснастка для шлифования. Проверять диаметр и крепление.', 'diameter mounting')
rule('насадка минерал',r'^минирал ø','насадка для обработки плитки','Насадка для обработки плитки. Маркировку и зернистость сверять с оригиналом.', 'diameter grit mounting')
rule('ролики для ворот',r'^ловитель ', 'T1285','Фиксирует створку ворот. Верхнее и нижнее исполнение различаются.', 'position series')
rule('ролики для ворот',r'^балка прокатная','направляющая балка откатных ворот','Несущий профиль для перемещения створки.', 'section length load')
rule('ролики для ворот',r'^опора ', 'T1486')
rule('запчасти на электроинструменты/кнопки',r'^кнопка ', 'кнопка электроинструмента','Сменная кнопка управления инструментом. Проверить модель и характеристики контактов.', 'model voltage current')
rule('направляющий для гкл',r'^направляющий','T0809')
rule('гофра для кабеля',r'гофра|металлорукав','T0865')
rule('площадка для хомутов',r'^площадка ', 'площадка для хомутов','Монтажная площадка для фиксации стяжки на поверхности.', 'dimensions mounting')
rule('трековые светильник',r'^соединитель для трековых','соединитель шинопровода','Соединяет секции шинопровода освещения.', 'shape series phases')
rule('трековые светильник',r'^треки .*шинопровод','T1003')
rule('электрика/катушка',r'^пустой барабан','T1112')
rule('электрика/катушка',r'^катушка .*м\b','T0986')
rule('электрика',r'^л-ка .*led|^св-диодный л-ка','T0593')
rule('адаптер для шланга',r'адаптер|grinda|росток','T1011')
rule('катушки для поливных шлангов',r'катушка','катушка для поливочного шланга','Барабан для намотки шланга. Учитывать наличие шланга в комплекте.', 'capacity diameter kit')
rule('лески и лески',r'^леска ', 'T1089')
rule('отрава для крыс/мышей',r'^(?:rubit|алигатор|дохс|зерноцин|мышиная смесь|оффлайн|приманка|тесто-сырные|чистый дом (?:зерно|тесто)|экозащита|эфа)','T1335')
rule('отрава от сорняков',r'^(rubit|торнадо|ураган)','T1373')
rule('для септиков',r'робик|биоактиватор|септик','T0920')
rule('масло двухтактное',r'масло|motul','T0448')
rule('очиститель труб',r'засор|труб|крот','очиститель труб','Средство для очистки сливных труб от засоров.', 'composition volume')
rule('бытовая химия',r'для мытья посуды','средство для мытья посуды')
rule('бытовая химия',r'антижир|удаления жира','средство для удаления жира','Очиститель жировых загрязнений.', 'application volume')
rule('бытовая химия',r'налета и ржавчины','очиститель налета и ржавчины','Очиститель минеральных отложений и ржавчины.', 'application volume')
rule('механизмы',r'^вертушка для механизма санузла','сантехническая завертка')
rule('стеклоизол',r'^стеклоизоляционная','стеклоизол','Рулонная гидроизоляция. Различать основу и вид защитного слоя.', 'grade thickness')
rule('фитинги металлические',r'^геба ','резьбовая обжимная муфта')
rule('фиксаторы для арматуры',r'^фиксатор для арматуры','фиксатор арматуры','Удерживает стержень на заданном расстоянии от опалубки.', 'height shape diameter')
rule('отбивашки',r'отбивашка','T1180')
rule('смывка',r'смывка .*краски|удалитель краски','T0414')
# Explicit name corrections independent of the shop's folder.
corrections = [
    ('наливные полы',r'маяк.*для наливн','маяк для наливного пола','Репер для контроля уровня при заливке пола.'),
    ('наливные полы',r'обувь|подошвы','краскоступы','Шипованные накладки для перемещения по свежему наливному полу.'),
    ('вентилятор',r'тепловентилятор','T0614',''),
    ('краски',r'распылитель краски','T0235',''),
    ('арматура',r'станок для гибк','арматурогиб',''),
    ('арматура',r'станок для резки','станок для резки арматуры','Станок для поперечной резки арматурных стержней.'),
]

def main():
    dictionary = load('Semantic_Dictionary_V5')
    resolved = load('Resolved_Items_V5')
    unknown = load('Unknown_Terms_V5')
    report = load('Validation_Report_V5')
    if any(k.get('update_id') == UPDATE for k in dictionary['knowledge_updates']):
        if '--rebuild' not in sys.argv or dictionary['knowledge_updates'][-1]['update_id'] != UPDATE:
            raise SystemExit('Already imported')
        def baseline(name):
            return json.loads((BACKUPS / (name+'_V5.json.before_ts_rinok.backup')).read_text('utf-8-sig'))
        dictionary,resolved,unknown,report = map(baseline,['Semantic_Dictionary','Resolved_Items','Unknown_Terms','Validation_Report'])
    types = {t['type_id']: t for t in dictionary['types']}
    by_term = {key(t['canonical_term']):t['type_id'] for t in types.values()}
    with SOURCE.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f,delimiter=';'))
    lookup = defaultdict(list)
    for row in rows:
        lookup[key(row['GoodName'])].append(row)
    def inventory():
        return Counter((x['name'], x['count'], json.dumps(x.get('attributes_raw'),sort_keys=True))
                       for x in resolved + [i for g in unknown for i in g['items']])
    before = inventory()
    # Shared type words in both sources are evidence, never a confirmed identity.
    phrases=defaultdict(set)
    for tid,t in types.items():
        for term in [t['canonical_term'],*t.get('aliases',[])]:
            if re.fullmatch(r'[а-яёА-ЯЁ -]{4,}',term):
                phrases[key(term)].add(tid)
    def evidence(name, path):
        tokens=re.findall('[а-яa-z0-9]+',key(name).split(' для ')[0])
        folder=' '.join(re.findall('[а-яa-z0-9]+',key(' '.join(path[2:]))))
        for start in range(min(3,len(tokens))):
            for size in range(min(4,len(tokens)-start),0,-1):
                phrase=' '.join(tokens[start:start+size])
                ids=phrases.get(phrase)
                if ids:
                    if len(ids)==1 and re.search(r'\b'+re.escape(phrase)+r'(?:ы|и|а|я|ов)?\b',folder):
                        return next(iter(ids))
                    return None
        return None
    audit, changes, pending, moved = [], [], [], Counter()
    original_types = len(types)
    def assign(term, definition, critical, path, name):
        tid = term if term in types else by_term.get(key(term))
        if not tid:
            tid = 'T%04d' % (1 + max(int(k[1:]) for k in types))
            by_term[key(term)] = tid
            types[tid] = dict(type_id=tid,canonical_term=term,category=path[1] if len(path)>1 else 'Строительные принадлежности',
                              definition=definition,aliases=[term],patterns=[],examples=[],
                              knowledge_source=dict(kind='product_name_and_catalog_review',date='2026-12-24'),
                              critical_attributes=critical)
            dictionary['types'].append(types[tid])
        t = types[tid]
        if name not in t.setdefault('examples',[]) and len(t['examples'])<8:
            t['examples'].append(name)
        if len(path)>1 and path not in t.setdefault('torgsoft_example_paths',[]):
            t['torgsoft_example_paths'].append(path)
        return tid
    def inspect(x, old=None):
        n = key(x['name'])
        cards = lookup.get(n,[])
        path = category(cards[0]) if len(cards)==1 else []
        folder = key('/'.join(path[1:]))
        prior = key(types[old]['canonical_term']) if old else ''
        found = [(term,desc,attrs) for parent,rx,term,desc,attrs in rules
                 if parent in folder and rx.search(n)]
        if old:
            for label,rx,term,desc in corrections:
                if prior == label and re.search(rx,n):
                    found = [(term,desc,[])]
        flags = []
        if not cards: flags.append('нет совпадения в CSV')
        if len(cards)>1: flags.append('несколько артикулов')
        if 'alvan' in n and 'kudo' in folder: flags.append('марка в папке отличается')
        if old=='T0375' and 'затирка' in folder:flags.append('ветка не соответствует декору')
        if len(found)>1: flags.append('несколько правил')
        tid = old
        if len(found)==1:
            term,desc,critical=found[0]
            candidate=by_term.get(key(term),term)
            if not old or prior in {'наливные полы','арматура','вентилятор','краски'}:
                tid=assign(term,desc,critical,path,x['name'])
            elif candidate!=old:
                flags.append('правило предполагает другой тип: '+candidate)
        if tid and tid!=old:
            x.update(type_id=tid,status='candidate_not_confirmed',classification_confidence='medium',
                     classification_evidence=UPDATE, torgsoft_good_ids=[r['GoodID'] for r in cards])
            x.pop('reason',None)
            changes.append(dict(name=x['name'],count=x['count'],before=old,after=tid,path=path,flags=flags))
        if old:
            lexical=evidence(n,path)
            if lexical and old!=lexical and tid==old:
                flags.append('совпадение слов в названии и ветке с типом '+lexical)
            audit.append(dict(name=x['name'],before=old,after=tid,path=path,flags=flags,
                              result='corrected' if tid!=old else 'review' if flags else 'consistent' if found or lexical==old else 'unverified'))
        return tid,path,flags
    for x in resolved:
        inspect(x,x['type_id'])
    for g in unknown:
        kept=[]
        for x in g['items']:
            tid,path,flags=inspect(x)
            if tid:
                x.setdefault('previous_group',g['group_key'])
                resolved.append(x)
                moved[tid]+=x['count']
            else:
                if path:
                    x['torgsoft_path']=path
                    x['reason']='Категория найдена, для определения типа нужны дополнительные признаки'
                if flags:x['review_flags']=flags
                kept.append(x)
        if kept:
            pending.append(dict(g,items=kept,count=sum(x['count'] for x in kept)))
    unknown=sorted(pending,key=lambda g:-g['count'])
    if inventory()!=before:raise ValueError('Inventory mismatch')
    # Exact evidence only. No transfer of an article or type across unrelated names.
    linked=defaultdict(set)
    raw={}
    for x in resolved:
        linked[key(x['name'])].add(x['type_id'])
        raw[key(x['name'])]=x.get('attributes_raw',{})
    for g in unknown:
        for x in g['items']:raw[key(x['name'])]=x.get('attributes_raw',{})
    products=[]
    for row in rows:
        card={k:row[k].strip() for k in ['GoodID','GoodName','Articul','GoodTypeFull','Description','Barcode',
             'ShortName','Color','TheSize','Material','Pack','PackSize'] if row[k].strip()}
        card['category_path']=category(row)
        products.append(card)
    sheets=defaultdict(list)
    for f in sorted(TS.glob('*.xlsx')):
        book=openpyxl.load_workbook(f,read_only=True,data_only=True)
        try:
            for name,art,*_ in book.active.iter_rows(min_row=2,values_only=True):
                if name and key(name):
                    sheets[key(name)].append(dict(name=str(name),article=str(art if art is not None else '').strip(),source=f.name))
        finally:
            book.close()
    for n,items in sheets.items():
        if n not in lookup:
            for x in items:
                products.append(dict(GoodName=x['name'],Articul=x['article'],source=x['source']))
    for card in products:
        n=key(card['GoodName'])
        if card.get('GoodID'):
            card['source']=SOURCE.name
            if n in sheets:card['xlsx_sources']=sheets[n]
        if len(linked[n])==1 and len(lookup.get(n,[]))<=1:
            card['candidate_type_id']=next(iter(linked[n]))
            card['type_source']='Resolved_Items_V5'
        elif n not in raw and len(lookup.get(n,[]))==1:
            candidate=evidence(n,card['category_path'])
            if candidate:
                card['candidate_type_id']=candidate
                card['type_source']='name_and_folder_candidate_only'
        if raw.get(n): card['attributes_raw']=raw[n]
    left=sum(g['count'] for g in unknown)
    stats=dict(update_id=UPDATE,date='2026-12-24',csv_rows=len(rows),new_types=len(types)-original_types,
               transferred_names=sum(not x['before'] for x in changes),transferred_occurrences=sum(moved.values()),
               review_summary=dict(Counter(x['result'] for x in audit)),remaining_unknown_occurrences=left,
               remaining_unknown_groups=len(unknown),v6_rows=len(products),v6_with_type=sum('candidate_type_id' in x for x in products))
    dictionary['knowledge_updates'].append(stats)
    report.update(dictionary_types_after=len(types),remaining_unknown_occurrences=left,remaining_unknown_groups=len(unknown),
                  newly_resolved_occurrences=report['input_unknown_occurrences']-left-report['ambiguous_occurrences'],csv_enrichment=stats)
    v6=dict(schema_version='6.0-draft',status='candidate_types_require_review',sources=[SOURCE.name]+[f.name for f in sorted(TS.glob('*.xlsx'))],
            stats=stats,types=dictionary['types'],products=products)
    output={'Semantic_Dictionary_V5':dictionary,'Unknown_Terms_V5':unknown,'Resolved_Items_V5':resolved,
            'Validation_Report_V5':report,'Product_Knowledge_V6':v6,
            'Torgsoft_Audit_V5':dict(stats=stats,changes=changes,prior_items=audit)}
    BACKUPS.mkdir(parents=True, exist_ok=True)
    for name,data in output.items():
        f=DIR/(name+'.json')
        backup=BACKUPS / (f.name+'.before_ts_rinok.backup')
        if f.exists() and not backup.exists():shutil.copy2(f,backup)
        tmp=f.with_suffix('.json.ts.tmp')
        tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n','utf8')
        tmp.replace(f)
    print(json.dumps(stats))
if __name__=='__main__':main()
