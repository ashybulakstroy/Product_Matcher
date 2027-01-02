"""CPU-only Real40 runtime, independent of the training dependencies."""
import json
import logging
import re
import threading
from collections import defaultdict
from time import perf_counter

import cv2
import numpy as np
import onnxruntime as ort
from App.config import ROOT, setting

BASE=ROOT/'models/tiny_receipt/real40_digits'
LOCK=threading.RLock()
_sessions=None
_lexicon=None
_log=logging.getLogger(__name__)

CYR='АВЕКМНОРСТХаеорсух'
LAT='ABEKMHOPCTXaeopcyx'
FOLD=str.maketrans(CYR,LAT)


def patch(a,x):
    x=int(x)
    left=max(0,x-16)
    right=min(a.shape[1],x+16)
    pic=np.zeros((40,32),np.float32)
    if left<right:pic[:,left-x+16:right-x+16]=a[:,left:right]
    return cv2.resize(pic,(20,24),interpolation=cv2.INTER_AREA)


class Check:
    def __init__(self):
        self.entries=[]
        self.positions=[]
        self.crops=[]
        self.index=[]
        self.flags=defaultdict(list)

    def __call__(self,row,line,a,seq,keep,logits,chars):
        pos=np.flatnonzero(keep)
        text=''.join(chars[i] for i in seq[pos])
        for j,c in enumerate(text):
            if not c.isdigit():continue
            t=int(pos[j])
            self.positions.append((a,t*4))
            z=logits[:,t]
            conf=float(1/np.exp(z-z.max()).sum())
            before=text[j-1] if j else ''
            after=text[j+1:j+2]
            embedded=before.isalpha() and after.isalpha()
            risk=embedded or conf<.90 or (c in '3568' and (before.isdigit() or after.isdigit()))
            if risk:
                self.crops.append(patch(a,t*4))
                self.index.append(len(self.entries))
            self.entries.append(dict(row=row,line=line,char=c,confidence=conf,embedded=embedded))

    def check(self,session):
        if not self.crops:return
        logits=session.run(None,{'patch':np.stack(self.crops)[:,None]})[0]
        probs=np.exp(logits-logits.max(1,keepdims=True))
        probs/=probs.sum(1,keepdims=True)
        for idx,p in zip(self.index,probs):
            d=self.entries[idx]
            c=d['char']
            v=int(p.argmax())
            d.update(second=str(v) if v<10 else 'буква',score=float(p[v]))
            if d['embedded'] or d['confidence']<.6 or (v!=int(c) and p[v]>.65):
                self.flags[d['row']].append(d)


def restore(text):
    def word(m):
        s=m.group()
        explicit=[c for c in s if c not in CYR+LAT]
        if not explicit:return s
        if all(c.isascii() for c in explicit):return s.translate(FOLD)
        if all(not c.isascii() for c in explicit):return s.translate(str.maketrans(LAT,CYR))
        return s
    return re.sub('[a-zA-ZА-Яа-яёЁ]+',word,text)


def fast(s,chars,lines,owners,context=True,audit=None,quality=None):
    inputs=[]
    for i,line in enumerate(lines):
        gray=line if line.ndim==2 else cv2.cvtColor(line,cv2.COLOR_BGR2GRAY)
        h,w=gray.shape
        lo,hi,_,_=cv2.minMaxLoc(gray)
        active=np.flatnonzero(gray.min(0)<hi-.36*(hi-lo))
        if len(active):w=min(w,int(active[-1]+h*.5+1))
        width=max(4,round(34*w/h))
        a=cv2.resize(gray[:,:w],(width,40)).astype(np.float32)
        scale=1.22/max(1,float(a.max()-a.min()))
        a*=-scale
        a-=a.min()+.11*1.22
        np.clip(a,0,1,out=a)
        inputs.append((width,i,a))
    inputs.sort()
    out=['']*len(lines)
    for k in range(0,len(inputs),6):
        chunk=inputs[k:k+6]
        batch=np.zeros((len(chunk),1,40,16*((chunk[-1][0]+15)//16)),np.float32)
        for j,(w,i,a) in enumerate(chunk):batch[j,0,:,:w]=a
        logits=s.run(None,{'line':batch})[0][:,:,0,:]
        y=logits.argmax(1)
        for idx,(seq,(_,i,a)) in enumerate(zip(y,chunk)):
            keep=seq!=0
            keep[1:] &= seq[1:]!=seq[:-1]
            out[i]=''.join(chars[c] for c in seq[keep]).strip()
            if quality is not None:
                z=logits[idx][:,keep]
                quality[i]=float(np.mean(1/np.exp(z-z.max(0)).sum(0))) if z.size else 0.
            if audit is not None:
                audit(owners[i],i,a,seq,keep,logits[idx],chars)
    merged=[[] for _ in range(max(owners)+1)]
    for i,t in zip(owners,out):merged[i].append(t)
    result=[' '.join(' '.join(x).split()) for x in merged]
    return [restore(t) for t in result] if context else result



def enabled():
    return setting('OCR_REAL40_ENABLE','1')=='1'


def load_session(path):
    opts=ort.SessionOptions()
    opts.intra_op_num_threads=2
    opts.inter_op_num_threads=1
    opts.add_session_config_entry('session.intra_op.allow_spinning','0')
    return ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])


def current_dir():
    pointer=BASE/'active.txt'
    if pointer.exists():
        revision=pointer.read_text().strip()
        if not re.fullmatch('[0-9a-f]{32}',revision):
            raise ValueError('Invalid Real40 revision')
        return BASE/revision
    return BASE


def sessions():
    global _sessions
    with LOCK:
        if _sessions is None:
            _sessions=(load_session(current_dir()/'real.onnx'),load_session(BASE/'verify.onnx'),
                       json.loads((BASE/'chars.json').read_text()))
        return _sessions


def set_catalog(entries):
    global _lexicon
    from .receipt_lexicon import Lexicon
    if enabled():
        from .product_evidence import build_fragments
        lex=Lexicon(e['name'] for e in entries if e.get('name'))
        if setting('OCR_NAME_FRAGMENTS','1')=='1':
            lex.fragments=build_fragments(lex.keys)
        _lexicon=lex


def infer(lines,audit=None):
    # Snapshot one generation under the publication lock. CPU sessions share
    # their existing thread pool; inputs and audit buffers belong to this call.
    model,verify,chars=sessions()
    q=[0.]*len(lines)
    if audit is None:audit=Check()
    parts=fast(model,chars,lines,list(range(len(lines))),False,audit,q)
    audit.check(verify)
    return parts,q,set(audit.flags)


def read_name(image,row_id,offset,audit=None):
    from .text_selective import segments,join
    from .experiment_rec_trace import record_rec
    start=perf_counter()
    gray=image if image.ndim==2 else cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    bands,_=segments(gray)
    if not bands:
        return None
    lines=[image[a:b] for a,b in bands]
    if image.ndim==2:lines=[cv2.cvtColor(a,cv2.COLOR_GRAY2BGR) for a in lines]
    parts,q,flags=infer([gray[a:b] for a,b in bands],audit)
    record_rec(model='real40',ms=(perf_counter()-start)*1000,image=lines)
    ox,oy=offset
    h,w=image.shape[:2]
    blocks=[]
    for i,(a,b) in enumerate(bands):
        blocks.append(dict(text=parts[i],confidence=q[i],model_id='real40',row_id=row_id,
                           column_id='name',cell_id=f'{row_id}-name',bbox=[ox,oy+a,ox+w,oy+b]))
    raw=restore(join(parts))
    risk=bool(flags or re.search(r'[бБВBЗзOoОоIlS][0-9](?![0-9])',raw))
    item=dict(text=raw,confidence=min(q),bbox=[ox,oy,ox+w,oy+h],cell_id=f'{row_id}-name',
              row_id=row_id,column_id='name',blocks=blocks,model_id='real40',
              model_ids=['real40'],strategy='real40',real40_raw=raw,real40_review=risk)
    lex=_lexicon
    if lex and raw:
        decoded=lex.decode(raw,risk)
        item.update(text=decoded.text,real40_status=decoded.status)
        # A missing digit has no digit patch for Check to inspect. Only flag
        # ambiguous prefixes when the whole name did not match the catalog.
        if decoded.status!='Совпало написание' and (
                re.search(r'(?<!\w)(?:[SЗБOОВBIl]\d{2,}|[Зб][хx×]\d|[Зб](?:мм|см|м)\b)',raw,re.I)
                or decoded.competing_number):
            item['real40_review']=risk=True
    # A unique literal catalog match can resolve weak letters, never numeric uncertainty.
    certain_word=(item.get('real40_status')=='Совпало написание' and min(q)>=.78
                  and all(conf>=.90 or not re.search(r'[\dØø]',part)
                          for part,conf in zip(parts,q)))
    if risk or not all(parts) or (min(q)<.90 and not certain_word):
        item['real40_retry']=True
    return item


def disputed_digits(audit,raw,alternative):
    """Classify just the disputed CTC positions with overlapping views."""
    from rapidfuzz.distance import Levenshtein
    from .receipt_lexicon import shape
    a,b=shape(raw),shape(alternative)
    digits=[i for i,c in enumerate(a) if c.isdigit()]
    if len(digits)!=len(audit.positions):return [],False
    targets=[]
    supported=True
    for op in Levenshtein.editops(a,b):
        src='' if op.tag=='insert' else a[op.src_pos]
        dst='' if op.tag=='delete' else b[op.dest_pos]
        if not src.isdigit():
            if dst.isdigit():supported=False
            continue
        index=digits.index(op.src_pos)
        targets.append((index,src,dst))
        # Only accept a letter instead of a false digit inside a printed word.
        pos=op.src_pos
        if not dst.isdigit() and not (dst.isalpha() and pos>0 and a[pos-1].isalpha()
                                      and a[pos+1:pos+2].isalpha()):
            supported=False
    if not targets:return [],False
    patches=[]
    # fast() groups lines by width, whereas raw is in reading order.
    order=sorted(range(len(audit.entries)),key=lambda i:audit.entries[i]['line'])
    for index,_,_ in targets:
        if audit.entries[order[index]]['char']!=a[digits[index]]:
            return [],False
        line,x=audit.positions[order[index]]
        patches.extend(patch(line,x+dx) for dx in (-3,-2,-1,0,1))
    logits=sessions()[1].run(None,{'patch':np.stack(patches)[:,None]})[0]
    prob=np.exp(logits-logits.max(1,keepdims=True))
    prob/=prob.sum(1,keepdims=True)
    checks=[]
    for (index,src,dst),group in zip(targets,prob.reshape(len(targets),5,-1)):
        avg=group.mean(0)
        label=int(avg.argmax())
        value=str(label) if label<10 else 'буква'
        votes=int((group.argmax(1)==label).sum())
        checks.append(dict(position=index,primary=src,backup=dst,value=value,
                           confidence=round(float(avg[label]),3),votes=votes))
        expected=dst if dst.isdigit() else 'буква'
        supported=supported and value==expected and votes>=4 and avg[label]>=.75
    return checks,bool(supported)


def word_confusion(raw,reference):
    """Confirm a false digit in an alphabetic word against a literal second reading."""
    from .receipt_lexicon import shape,signature,codes
    from rapidfuzz.fuzz import ratio
    letters={'3':'З','0':'О','6':'б','8':'В'}
    words={shape(w) for w in re.findall(r'(?<!\w)[А-Яа-яёЁ]{4,}(?!\w)',reference)}

    def fix(match):
        token=match[0]
        digit=next((c for c in token if c.isdigit()),'')
        if digit not in letters:return token
        corrected=token.replace(digit,letters[digit],1)
        return corrected if shape(corrected) in words else token

    corrected=re.sub(r'(?<!\w)[А-Яа-яёЁa-zA-Z0-9]{4,}(?!\w)',fix,raw)
    return (corrected!=raw and signature(corrected)==signature(reference)
            and codes(corrected)==codes(reference) and ratio(shape(corrected),shape(reference))>=90)


def diameter_reading(raw,secondary,lex):
    """Keep a printed Ø when the other OCR used a round letter or a zero."""
    from .receipt_lexicon import signature,codes,shape
    from rapidfuzz.fuzz import ratio
    if 'Ø' not in raw:return None
    corrected=re.sub(r'(?<!\w)[ОO0](?=\d)','Ø',secondary)
    if (corrected==secondary or signature(corrected)!=signature(raw)
            or codes(corrected)!=codes(raw) or ratio(shape(raw),shape(corrected))<85):
        return None
    result=lex.constrained(corrected,True)
    if result.score==100:return result.text


def second_view(image,mode):
    """Read one alternate view, leaving the original CTC evidence intact."""
    from .text_selective import segments,join
    from .experiment_rec_trace import record_rec
    start=perf_counter()
    if image.ndim==2:image=cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
    if mode=='lighting':
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        size=min(41,max(5,(len(gray)//3)|1))
        kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(size,size))
        background=cv2.morphologyEx(gray,cv2.MORPH_CLOSE,kernel)
        view=cv2.cvtColor(255-cv2.subtract(background,gray),cv2.COLOR_GRAY2BGR)
    elif mode=='border':
        view=cv2.copyMakeBorder(image,2,2,3,3,cv2.BORDER_CONSTANT,value=[float(image.max())]*3)
    else:
        view=cv2.resize(image,None,fx=1.13 if mode=='wide' else .91,fy=1)
    bands,_=segments(view)
    if not bands:return '',0.,False
    lines=[view[a:b] for a,b in bands]
    parts,q,flags=infer(lines)
    record_rec(model='real40',ms=(perf_counter()-start)*1000,image=lines)
    return restore(join(parts)),min(q),bool(flags or not all(parts))


def confirm_reading(image,primary,backup,exact,lex,views=None):
    """Only accept character evidence from the image, never nearest-name guesses."""
    from .receipt_lexicon import signature,codes,shape,competing_number
    from rapidfuzz.fuzz import ratio
    raw=primary['real40_raw']
    original=signature(raw)
    other=signature(backup['text'])
    conflict=original!=other
    if exact and word_confusion(raw,exact.text):
        return exact.text,'word',True
    if conflict and not exact:
        diameter=diameter_reading(raw,backup['text'],lex)
        if diameter:return diameter,'diameter',True
    if image is None:return None
    if primary['confidence']<.60:
        mode='lighting'
    elif conflict and exact:
        extra_zero=(re.search(r'[a-zа-я]0[a-zа-я]',raw,re.I)
                    and tuple(n for n in original[0] if n!='0')==other[0])
        missing_group=len(original[0])!=len(other[0]) and not extra_zero
        mode='wide' if missing_group or len(raw)<.8*len(backup['text']) else 'border'
        if competing_number(raw,exact.text) and primary['confidence']>=.90:
            mode='wide'
    else:
        mode='narrow'
    text,q,risk=views[mode] if views and mode in views else second_view(image,mode)
    if not text or q<.72:return None
    sig=signature(text)
    candidate=lex.constrained(text,True)
    literal=candidate.score==100
    if literal and sig==original and codes(text)==codes(raw) and ratio(shape(raw),shape(text))>=90:
        return candidate.text,mode,risk
    if mode=='lighting' and literal and not risk and q>=.94 and len(text)>2*len(raw):
        return candidate.text,mode,True
    # A second model and the alternate view must agree on the disputed
    # values. An exact catalog name must also be read in one of the views.
    if conflict and sig==other and ratio(shape(text),shape(backup['text']))>=85:
        if codes(text)==codes(backup['text']):
            if literal:return candidate.text,mode,True
            if exact:return exact.text,mode,True
        # Punctuation lost after a dimension may join its unit with the
        # next word. Require the complete printed dimension in both views.
        if exact and compatible_codes(text,backup['text']):
            return exact.text,mode,True
    return None


def compatible_codes(text,reference):
    from .receipt_lexicon import codes
    observed,expected=codes(text),codes(reference)
    return len(observed)==len(expected) and all(
        a==b or (re.fullmatch(r'\d+x\d+(?:мм|см|м)',b) and a.startswith(b)
                 and a[len(b):].isalpha()) for a,b in zip(observed,expected))


def numeric_confusion(raw, reference):
    """Allow one lookalike inside a number, preserving actual digits and codes."""
    from .receipt_lexicon import signature, codes
    digits = str.maketrans('ОоOoЗзбВB', '000033688')
    corrected = re.sub(r'(?<![^\WØø])(?=\d|.\d|./\d)\d*[ОоOoЗзбВB]\d*(?!\w)',
                       lambda m: m[0].translate(digits), raw)
    return (sum(a != b for a, b in zip(raw, corrected)) == 1
            and signature(corrected) == signature(reference)
            and codes(corrected) == codes(reference))


def _confirmed_word_digits(raw, alternate, name, lex):
    """Discard isolated false digits only inside long Cyrillic words."""
    from rapidfuzz.distance import Levenshtein
    from .receipt_lexicon import signature, codes, shape
    words = [re.findall(r'\w+', s) for s in (raw, alternate, name)]
    if not len(words[0]) == len(words[1]) == len(words[2]):
        return False
    def clean(m):
        token = m[0]
        if re.fullmatch(r'[А-Яа-яЁё]+[0-9][А-Яа-яЁё]*',token) and len(token)>=5:
            return re.sub(r'\d','',token)
        return token
    corrected = re.sub(r'\w+',clean,raw)
    if corrected==raw:
        return False
    for text in (corrected,alternate):
        if signature(text)!=signature(name) or codes(text)!=codes(name):
            return False
    for first,second,target in zip(*words):
        if first!=target and any(ch.isdigit() for ch in first) and not target.isalpha():
            if shape(first)!=shape(target):
                return False
        limit = min(2,len(target)//3)
        reference = shape(target.casefold())
        if Levenshtein.distance(shape(second.casefold()),reference)>limit:
            return False
        if Levenshtein.distance(shape(first.casefold()),reference)>limit+int(any(c.isdigit() for c in first)):
            return False
    matches = lex.fast_candidates(alternate)
    return bool(matches and matches[0][2]==name and matches[0][1]>=.75
                and (len(matches)==1 or matches[0][1]-matches[1][1]>=.05))


def fast_catalog_route(primary,lex,image=None,views=None):
    """Optional low-CPU path. A skipped retry does not imply automatic approval."""
    from .receipt_lexicon import codes,signature,competing_number,shape,catalog_spelling
    from rapidfuzz.fuzz import ratio
    raw=primary['real40_raw']
    if not raw:return None
    matches=lex.fast_candidates(raw)
    found=bool(matches and matches[0][1]>=.70)
    if not found and primary['confidence']<.88:return None
    cell=primary.copy()
    cell.pop('real40_retry',None)
    cell['real40_fast']=True
    if found:
        _,score,name=matches[0]
        cell['real40_similarity']=round(score,4)
        unique=len(matches)==1 or score-matches[1][1]>=.03
        if unique and signature(raw)!=signature(name):
            confirmation = ('numeric' if numeric_confusion(raw,name) else
                            'word' if word_confusion(raw,name) else None)
            if confirmation:
                cell.update(text=name,real40_status='По справочнику',
                            real40_confirmation=confirmation,real40_review=False,
                            text_review_required=False,text_review_reasons=[])
                cell.pop('real40_suggestion',None)
                return cell
        # A close numeric sibling is not a reason to lose the spelling
        # shared by both references. Keep the observed code and require review.
        if (not unique and competing_number(name,matches[1][2])
                and signature(raw)==signature(name) and codes(raw)==codes(name)):
            cell.update(text=name,real40_status='Проверить код')
        if not unique and word_confusion(raw,name) and not word_confusion(raw,matches[1][2]):
            unique=True
        if unique and signature(raw)==signature(name) and codes(raw)==codes(name):
            cell.update(text=name,real40_status='По справочнику')
            if score>=.94 and not primary['real40_review']:return cell
        elif unique:
            cell['real40_suggestion']=name
            # A catalog entry is not an independent OCR reading. Keep review
            # mandatory even when a second Real40 view supports its numbers.
            if word_confusion(raw,name):
                cell.update(text=name,real40_confirmation='word')
            elif (image is not None and signature(raw)!=signature(name)
                  and catalog_spelling(raw)!=catalog_spelling(name)):
                numbers=signature(raw)[0]
                target=signature(name)[0]
                extra_zero=tuple(n for n in numbers if n!='0')==target
                wide=(len(numbers)!=len(target) and not extra_zero
                      or competing_number(raw,name) and primary['confidence']>=.90)
                mode='wide' if wide else 'border'
                text,q,risk=second_view(image,mode)
                if views is not None:views[mode]=(text,q,risk)
                if (not risk and q>=.85 and score>=.75
                        and (len(matches)==1 or score-matches[1][1]>=.05)
                        and _confirmed_word_digits(raw,text,name,lex)):
                    cell.update(text=name,real40_confirmation='word_digits',
                                real40_secondary=text,real40_status='По справочнику',
                                real40_review=False,text_review_required=False,text_review_reasons=[])
                    cell.pop('real40_suggestion',None)
                    return cell
                if q>=.75 and signature(text)==signature(name) and compatible_codes(text,name):
                    if ratio(shape(text),shape(name))>=85:
                        cell.update(text=name,real40_confirmation=mode)
                if cell['text']!=name and competing_number(raw,name):
                    return None
            if cell['text']==name:cell.pop('real40_suggestion',None)
    cell.update(real40_review=True,text_review_required=True,
                text_review_reasons=['real40_fast_review'])
    return cell


def _catalog_before_repeat(primary, lex):
    """Require agreement between the constrained and unrestricted name searches."""
    from .receipt_lexicon import signature, codes
    raw = primary['real40_raw']
    if primary.get('real40_review') or primary.get('confidence', 0) < .90:
        return False
    match = lex.constrained(raw)
    if match.status != 'Предложение для проверки' or match.score < 94:
        return False
    if signature(raw) != signature(match.text) or codes(raw) != codes(match.text):
        return False
    ranked = lex.fast_candidates(raw)
    if not ranked or ranked[0][2] != match.text or ranked[0][1] < .90:
        return False
    if len(ranked) > 1 and ranked[0][1] - ranked[1][1] < .05:
        return False
    primary.update(text=match.text, real40_status='По справочнику', real40_confirmation='catalog')
    return True


def _digit_before_backup(primary, audit, lex):
    """A single flagged digit, read again from its own image coordinates."""
    from .receipt_lexicon import codes, shape, unroll
    raw=primary['real40_raw']
    if not audit.flags or len(audit.entries)!=len(re.findall(r'\d',raw)):
        return None
    flagged=[v for values in audit.flags.values() for v in values]
    if len(flagged)!=1 or flagged[0].get('embedded'):
        return None
    flag=flagged[0]
    if not flag.get('second','').isdigit() or flag['second']==flag['char'] or flag.get('score',0)<.90:
        return None
    ordered=sorted(audit.entries,key=lambda e:e['line'])
    index=next(i for i,e in enumerate(ordered) if e is flag)
    pos=list(re.finditer(r'\d',raw))[index].start()
    corrected=raw[:pos]+flag['second']+raw[pos+1:]
    if codes(raw)!=codes(corrected) or lex.direct.get(shape(raw)) or lex.direct.get(shape(unroll(raw))):
        return None
    exact=lex.constrained(corrected)
    if exact.score!=100 or exact.status!='Совпало написание':
        return None
    checks,ok=disputed_digits(audit,raw,corrected)
    if not ok or len(checks)!=1 or checks[0]['votes']!=5 or checks[0]['confidence']<.97:
        return None
    # Preserve review for a number changed by OCR, even with a catalog hit.
    cell=dict(primary,text=exact.text,real40_confirmation='digit_crop',
              real40_digit_checks=checks,real40_review=True,text_review_required=True,
              text_review_reasons=['real40_digit_crop'])
    cell.pop('real40_retry',None)
    return cell


def route(image,row_id,offset,legacy):
    from .receipt_lexicon import signature,shape
    audit=Check()
    try:
        primary=read_name(image,row_id,offset,audit)
    except Exception:
        _log.exception('Real40 unavailable, using previous name recognizer')
        primary=None
    if primary and not primary.get('real40_retry'):
        if _lexicon and primary.get('real40_status')=='Предложение для проверки':
            if setting('OCR_REAL40_FAST_CATALOG','1')=='1':
                try:
                    if _catalog_before_repeat(primary, _lexicon):
                        return primary
                except Exception:
                    _log.exception('Catalog lookup failed, retaining alternate view')
            try:
                result=confirm_reading(image,primary,primary,None,_lexicon)
                if result and not result[2]:
                    primary.update(text=result[0],real40_confirmation=result[1],
                                   real40_status='Подтверждено повторным чтением')
            except Exception:
                _log.exception('Real40 alternate view failed')
        return primary
    views={}
    if primary and _lexicon and image is not None and setting('OCR_REAL40_FAST_CATALOG','1')=='1':
        try:
            if audit.flags and setting('OCR_LOCAL_DIGIT_CHECK','1')=='1':
                digit=_digit_before_backup(primary,audit,_lexicon)
                if digit:
                    return digit
            fast_result=fast_catalog_route(primary,_lexicon,image,views)
            if (not primary.get('real40_review') and primary.get('confidence',0)>=.80
                    and all(b.get('text') for b in primary.get('blocks',[]))
                    and (not fast_result or fast_result.get('real40_review'))
                    and hasattr(_lexicon,'fragments') and setting('OCR_NAME_FRAGMENTS','1')=='1'):
                from .product_evidence import fragment_match
                name=fragment_match(primary['real40_raw'],_lexicon)
                if name:
                    cell=dict(primary,text=name,real40_confirmation='fragments',
                              real40_status='По справочнику')
                    cell.pop('real40_retry',None)
                    return cell
            if fast_result:return fast_result
        except Exception:
            _log.exception('Fast catalog check failed, using backup')
    try:
        backup=legacy()
    except Exception:
        if not primary:raise
        _log.exception('Backup name recognition failed')
        primary.update(real40_review=True,text_review_required=True)
        return primary
    if not primary:
        backup['real40_fallback']='unavailable_or_no_bands'
        return backup
    conflict=signature(primary['text'])!=signature(backup['text'])
    review=bool(primary['real40_review'] or conflict)
    lex=_lexicon
    exact=lex.constrained(backup['text'],True) if lex and backup['text'] else None
    backup_exact=bool(exact and exact.score==100)
    primary_exact=primary.get('real40_status')=='Совпало написание'
    checks=[]
    verified=False
    if conflict and backup['text']:
        try:
            checks,verified=disputed_digits(audit,primary['real40_raw'],backup['text'])
        except Exception:
            _log.exception('Digit confirmation failed')
        # A digit classifier cannot confirm a changed unit, decimal separator or brand.
        if verified:
            replacements={d['position']:d['backup'] for d in checks}
            positions=iter(range(len(audit.positions)))
            corrected=re.sub(r'\d',lambda m:replacements.get(next(positions),m[0]),primary['real40_raw'])
            verified=shape(corrected)==shape(backup['text'])
    chosen=primary
    verified_word=verified and word_confusion(primary['real40_raw'],backup['text'])
    if backup['text'] and (not primary['text'] or (conflict and verified and (backup_exact or verified_word))
            or (not conflict and not primary_exact and (backup_exact or
                (backup.get('confidence') or 0)>primary['confidence']))):
        chosen=backup.copy()
        if backup_exact:chosen['text']=exact.text
    if chosen is not primary and verified_word:
        chosen['real40_confirmation']='word'
    backup_confirmed=chosen is not primary and (backup_exact or verified_word)
    if (lex and not primary_exact and not backup_confirmed
            and lex.constrained(primary['real40_raw'],True).score!=100):
        try:
            result=confirm_reading(image,primary,backup,exact if backup_exact else None,lex,views)
            if result:
                text,mode,uncertain=result
                chosen=backup.copy() if backup_exact and text==exact.text else primary.copy()
                chosen.update(text=text,real40_confirmation=mode,
                              real40_status='Подтверждено повторным чтением')
                review=review or uncertain
        except Exception:
            _log.exception('Real40 alternate view failed')
    if checks:chosen['real40_digit_checks']=checks
    if conflict and backup_exact and chosen is primary:
        chosen['real40_suggestion']=exact.text
    chosen.update(real40_raw=primary['real40_raw'],real40_fallback=backup.get('model_id','legacy'),
                  real40_secondary=backup['text'],real40_review=review)
    if review:
        chosen.update(text_review_required=True,text_review_reasons=['real40_numeric_uncertainty'])
    return chosen
