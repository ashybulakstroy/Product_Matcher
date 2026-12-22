"""Local OCR examples. Each record refers only to the original in its own job."""
from collections import defaultdict, Counter
from contextvars import ContextVar
from hashlib import sha256
import json
import logging
import re

import cv2
import numpy as np
from App.ocr.p1_numbers import parse_number

active = ContextVar('receipt_memory', default=None)
FILE = 'ocr_training.json'


def load(path):
    return json.loads(path.read_bytes())


def write(path, data):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False), encoding='utf8')
    tmp.replace(path)


def crop(image, points):
    points = np.float32(points)
    a,b,c,d = points[[0,8,16,24] if len(points)==32 else [0,len(points)//2-1,len(points)//2,-1]]
    w,h = round(float(np.linalg.norm(a-b))),round(float(np.linalg.norm(a-d)))
    if not (8 <= w <= image.shape[1]*2 and 8 <= h <= image.shape[0]*2):
        raise ValueError('Invalid cell dimensions')
    mat = cv2.getPerspectiveTransform(np.float32([a,b,c,d]),np.float32([[0,0],[w,0],[w,h],[0,h]]))
    return cv2.warpPerspective(image,mat,(w,h))[2:-2,2:-2]


def header(image, box):
    x,y,u,v = np.rint(box).astype(int)
    if not (0 <= x < u <= image.shape[1] and 0 <= y < v <= image.shape[0]):
        return
    # Part above the table, excluding the table contents.
    top = max(0,y-round((u-x)*.55))
    if y-top < 32:
        return
    thumb = cv2.resize(image[top:y,x:u],(40,24),interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY).astype(float) if thumb.ndim==3 else thumb.astype(float)
    gray -= gray.mean()
    if gray.std() >= 3:
        return (gray/np.linalg.norm(gray)).ravel()


def ocr_rejection(d):
    g = d['geometry']
    if g['state'] != 'candidate_supported':
        return 'partial_grid'
    if d['math_match'] is not True or d['ocr_validation_status'] != 'consistent':
        return 'math_or_review'
    if d['numeric_auto_corrections']['status'] != 'not_needed' or d.get('ocr_user_action_required'):
        return 'correction'
    total = parse_number(d['total'])
    if not total or total != parse_number(d['computed_total']):
        return 'total'
    focus = d.get('footer_focus') or {}
    focus_confirmed = (focus.get('status') == 'grid_boxed_total' or
                       (focus.get('accepted') is True and parse_number(focus.get('result')) == total))
    if (g['total_state'] != 'boxed_candidate' or not focus_confirmed or
            not any(parse_number(x['text']) == total for x in d['footer_ocr'])):
        return 'printed_total'
    rows, cols = g['line_support']
    if (rows or 0) < .40 or (cols or 0) < .40:
        return 'weak_lines'
    ordinals = g.get('printed_ordinals', {})
    if ordinals.get('status') != 'consistent':
        return 'ordinals'
    numbers = {m['row']: m['value'] for m in ordinals['final']['matches']}
    subtotal = products = 0
    for i, row in enumerate(d['rows'], 1):
        if row['kind'] == 'product':
            products += 1
            if numbers.get(i) != products:
                return 'ordinals'
        elif row['kind'] != 'tax' or i != len(d['rows']):
            return 'unexpected_row'
        cells = row['cells']
        if not cells['name']['text'].strip():
            return 'missing_name'
        q, p = [parse_number(cells[k]['text']) for k in ('quantity', 'price')]
        if not q or not p or q*p != parse_number(row['line_total']):
            return 'row_math'
        if 'printed_total' in cells and parse_number(cells['printed_total']['text']) != q*p:
            return 'printed_line_total'
        subtotal += q*p
    if not products or subtotal != total:
        return 'sum'


def record(job, label, held):
    original = load(job/'receipt.json')
    edited = (job/'receipt_edited.json').exists()
    if not edited and original.get('cache',{}).get('hit'):
        return
    data = load(job/'receipt_edited.json') if edited else original
    if not edited and ocr_rejection(original):
        return
    source = sha256((job/'input.bin').read_bytes()).hexdigest()
    if source in held or (not edited and label['tier'] not in ('HARD','SILVER')):
        return
    if not data.get('math_match') or data.get('ocr_validation_status') != 'consistent':
        return
    g = original['geometry']
    with np.load(job/'grid_mesh.npz', allow_pickle=False) as mesh:
        cells, amount = mesh['cells'], mesh['amount']
    if len(cells)!=len(data['rows'])+1 or g['state']!='candidate_supported':
        return
    image = cv2.imdecode(np.fromfile(job/'original.png',np.uint8),1)
    pixels = sha256(image).hexdigest()
    if edited:
        from .collector import bounds
        if not bounds(dict(cells=cells,amount=amount),image,len(data['rows'])):
            return
    elif pixels!=label['pixels']:
        return
    samples, names = [], []
    for i,(before,row) in enumerate(zip(original['rows'],data['rows']),1):
        if row['row_id']!=i or row['kind']!=before['kind']:
            return
        for field, col in g['columns'].items():
            if field not in row['cells']:
                continue
            cell = row['cells'][field]
            text = str(cell['text']).strip()
            old = str(before['cells'][field]['text']).strip()
            if field=='name':
                if row['kind']=='product' and text and (not edited or old!=text):
                    names.append(dict(row=i,raw=before['cells'][field].get('before_dictionary',old),
                                      text=text,manual=edited))
                continue
            if field=='number' and row['kind']=='tax':
                continue
            if edited and not (cell.get('user_verified') and text!=old):
                continue
            if not edited and field!='number' and (cell.get('confidence') or 0)<.9:
                continue
            if parse_number(text) is not None:
                samples.append(dict(row=i,col=col,field=field,text=text,before=old,kind=row['kind']))
    if len(amount)>=4 and (not edited or (data.get('user_total_verified') and data['total']!=original['total'])):
        samples.append(dict(row=0,field='total',text=data['total'],before=original['total']))
    pts = cells.reshape(-1,2)
    box = np.r_[pts.min(0),pts.max(0)]
    signature = header(image,box)
    widths = np.linalg.norm(cells[:,:,8]-cells[:,:,0],axis=2).mean(0)
    template = None
    if not edited and signature is not None:
        template = dict(header=signature.round(5).tolist(), widths=(widths/widths.sum()).tolist(),rows=len(cells),
                        aspect=float(np.ptp(pts[:,1])/np.ptp(pts[:,0])),
                        route=g['routing'].get('fastest_decision'), grid_ms=g['timings_ms']['internal_total'])
    return dict(source=source,pixels=pixels,manual=edited,samples=samples,names=names,template=template)


def records(folder, held):
    for path in folder.glob('*/'+FILE):
        try:
            data = load(path)
            if data['source'] in held or data['manual']!=(path.parent/'receipt_edited.json').exists():
                continue
            template = data.get('template')
            if template and 'rows' not in template:
                template['rows'] = 1 + len(load(path.parent/'receipt.json')['rows'])
                write(path,data)
            yield path.parent,data
        except (ValueError, KeyError, OSError):
            logging.exception('Invalid training record %s',path)


class Memory:
    def __init__(self,folder):
        self.folder = folder
        self.entries = {}
        self.aliases = {}
        self.templates = ()
        self.stats = {}

    def restore(self, held):
        for job,data in records(self.folder,held):
            self.entries[job.name] = data
        self.refresh()

    def refresh(self):
        options = defaultdict(set)
        templates = []
        products = Counter()
        counts = Counter()
        for item in self.entries.values():
            for name in item['names']:
                products[name['text']] += 1
                if name['manual']:
                    options[name['raw']].add(name['text'])
            counts.update(s['field'] for s in item['samples'])
            t = item['template']
            if t and t['route'] in ('repair','wrapped_product') and len(t['widths'])==4:
                templates.append((np.asarray(t['header']),t))
        self.aliases = {raw:next(iter(v)) for raw,v in options.items() if len(v)==1}
        self.templates = tuple(templates[-256:])
        self.stats = dict(products=len(products),manual_names=len(self.aliases),numeric_cells=dict(counts),
                          templates=sum(bool(x['template']) for x in self.entries.values()),
                          manual_receipts=sum(x['manual'] for x in self.entries.values()))

    def collect(self,job,label,held):
        data = record(job,label,held)
        if data:
            write(job/FILE,data)
            self.entries[job.name]=data
        else:
            self.entries.pop(job.name,None)
            (job/FILE).unlink(missing_ok=True)
        self.refresh()
        return data

    def preferred(self,image,box):
        if not self.templates:
            return
        aspect = (box[3]-box[1])/(box[2]-box[0])
        candidates = [(a,t) for a,t in self.templates if abs(t['aspect']-aspect)<.04]
        if candidates:
            key = header(image,box)
            if key is not None:
                matches = [(a@key,t) for a,t in candidates if a@key>.85]
                if len({(t['route'],t['rows']) for _,t in matches})==1:
                    return max(matches,key=lambda pair:pair[0])[1]


def template_lookup(image,box):
    memory = active.get()
    if memory:
        return memory.preferred(image,box)


def restore_name(cell, image):
    from App.ocr.diameter import diameter
    text = diameter(cell,image)
    if text!=cell['text']:
        cell['before_diameter'] = cell['text']
        cell['text'] = text
    memory = active.get()
    target = memory.aliases.get(text) if memory else None
    if target and target!=text:
        # Never transpose a different diameter, size or part number across photos.
        signature = r'Ø|\w*\d\w*(?:[.,]\d+)?'
        if re.findall(signature,text) != re.findall(signature,target):
            cell['name_suggestion'] = target
            cell['text_review_required'] = True
        else:
            cell['before_dictionary'] = text
            cell['text'] = target
