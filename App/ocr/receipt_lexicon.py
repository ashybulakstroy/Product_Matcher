"""Catalog-constrained decoding of receipt names. Preserve original text and abstentions."""
from collections import defaultdict
from dataclasses import dataclass
import re
from rapidfuzz import fuzz,process
from rapidfuzz.distance import Levenshtein
from .real40 import FOLD

def shape(text):
    return re.sub(r'\s+', '', text.translate(FOLD).lower()).replace('ё','е')


def unroll(text):
    return re.sub(r'(?<=[A-Za-zА-Яа-яЁё])-\s+(?=[A-Za-zА-Яа-яЁё,."])','',text)


def catalog_spelling(text):
    """Compare spelling without changing stored OCR or catalog display text."""
    text = re.sub(r'(?<=\d)\s*(?:[хХxX×]\s*)+(?=\d)', 'x', text)
    return ' '.join(text.casefold().split())


def signature(text):
    # Digit sequences, dimension operators and explicit numeric punctuation.
    text=text.translate(FOLD)
    return (tuple(re.findall(r'\d+',text)),
            tuple(re.findall(r'(?<=\d)\s*([.,/хx×*:+-])\s*(?=\d)',text)),
            tuple(re.findall(r'[Øø°½¼¾№×]',text)),
            tuple(re.findall(r'[Øø]\s*(\d+)',text)))


def codes(text):
    return tuple(shape(t) for t in re.findall(r'(?<!\w)(?=\w*\d)(?=\w*[^\W\d_])\w+',text))


def competing_number(raw,suggestion):
    """A nearby numeric variant warrants review, never automatic substitution."""
    if not suggestion:return False
    a,b=shape(raw),shape(suggestion)
    return (re.findall(r'\d+',a)!=re.findall(r'\d+',b)
            and re.sub(r'\d+','#',a)==re.sub(r'\d+','#',b))


@dataclass(frozen=True)
class Result:
    text:str
    status:str
    score:float
    suggestion:str=''
    competing_number:bool=False


class Lexicon:
    def __init__(self,names):
        self.index=defaultdict(dict)
        self.words=defaultdict(set)
        self.grams=defaultdict(list)
        self.keys={}
        self.direct=defaultdict(list)
        for name in sorted(set(names)):
            key=shape(name)
            self.keys[name]=key
            self.direct[key].append(name)
            self.index[signature(name)][name]=key
            for gram in set(key[i:i+3] for i in range(len(key)-2)):
                self.grams[gram].append(name)
            for token in re.findall(r'[A-Za-zА-Яа-яЁё]{3,}',name):
                self.words[shape(token)].add(token)

    def typography(self,text,reference=''):
        if not reference:
            def choose(m):
                forms=self.words.get(shape(m.group()))
                if not forms:return m.group()
                w=m.group()
                # Correct mixed-case corruption only when spelling is unambiguous.
                if w.isupper() or w.islower() or w.istitle():return w
                return next(iter(forms)) if len(forms)==1 else w
            return re.sub(r'(?<!\w)[A-Za-zА-Яа-яЁё]{3,}(?!\w)',choose,text)
        # Project only visually equivalent letters. Keep all numbers and separators.
        result=list(text)
        positions=[i for i,c in enumerate(text) if not c.isspace()]
        ref=''.join(reference.split())
        a,b=shape(text),shape(reference)
        if len(a)!=len(positions) or len(b)!=len(ref):return text
        for op in Levenshtein.opcodes(a,b):
            if op.tag!='equal':continue
            for src,dest in zip(range(op.src_start,op.src_end),range(op.dest_start,op.dest_end)):
                i=positions[src]
                if ref[dest].isalpha() and text[i].isalpha() and text[i].lower()!='ё' and ref[dest].lower()!='ё':
                    result[i]=ref[dest]
        updated=''.join(result)
        return updated if signature(updated)==signature(text) and codes(updated)==codes(text) else text

    def shortlist(self,query):
        pools=[self.grams[g] for g in set(query[i:i+3] for i in range(len(query)-2)) if g in self.grams]
        return {t:self.keys[t] for pool in sorted(pools,key=lambda p:(len(p),p[0]))[:10] if len(pool)<=500 for t in pool}

    def fast_candidates(self,text):
        query=shape(unroll(text))
        return process.extract(query,self.shortlist(query),limit=2,
                               scorer=Levenshtein.normalized_similarity,score_cutoff=.67)

    def propose(self,text):
        # Relaxed search is only for the separate human review column.
        query=shape(unroll(text))
        if len(query)<8:return ''
        choices=self.shortlist(query)
        best=process.extract(query,choices,limit=2,scorer=fuzz.ratio,score_cutoff=72)
        if not best or best[0][1]<82 or len(best)>1 and best[0][1]-best[1][1]<3:return ''
        return best[0][2]

    def decode(self,text,review=False,alternative=''):
        r=self.constrained(text,review)
        if r.status=='Совпало написание' or r.score==100:return r
        suggestion=r.text if r.status=='Предложение для проверки' else self.propose(text)
        if alternative and alternative!=text:
            other=self.constrained(alternative,False)
            if other.score==100 and signature(text)==signature(other.text) and codes(text)==codes(other.text):
                return Result(other.text,'Проверить цифры' if review else 'Подтверждено повторным чтением',100)
            if not suggestion and other.score==100:suggestion=other.text
        # Retain the review signal even when a conflicting identifier must
        # be hidden from the list of suggestions.
        numeric_conflict=competing_number(text,suggestion)
        if suggestion and signature(text)!=signature(suggestion):
            # Do not offer new numeric identifiers or extra groups absent in OCR.
            if len(re.findall(r'\d+',suggestion))>len(re.findall(r'\d+',text)):
                suggestion=''
            elif any(len(t)>=3 and t not in text for t in re.findall(r'\d+',suggestion)):
                suggestion=''
        displayed=self.typography(text,suggestion)
        return Result(displayed,r.status,r.score,suggestion if suggestion!=displayed else '',numeric_conflict)

    def constrained(self,text,review=False):
        text=self.typography(text)
        exact={n for query in (shape(text),shape(unroll(text))) for n in self.direct.get(query,())}
        if len(exact)==1:
            candidate=next(iter(exact))
            if signature(candidate)==signature(text) and codes(candidate)==codes(text):
                return Result(candidate,'Проверить цифры' if review else 'Совпало написание',100)
        if review:
            return Result(text,'Проверить цифры',0)
        pool=self.index.get(signature(text))
        if not pool:
            return Result(text,'Нет совпадения',0)
        best={}
        for query in {shape(unroll(text)),shape(text)}:
            if not query:continue
            for _,score,name in process.extract(query,pool,scorer=fuzz.ratio,limit=5,score_cutoff=85):
                best[name]=max(score,best.get(name,0))
        ranked=sorted(best,key=lambda k:(-best[k],k))
        if not ranked:return Result(text,'Нет совпадения',0)
        name=ranked[0]
        top=best[name]
        if len(ranked)>1 and top-best[ranked[1]]<3:
            return Result(text,'Неоднозначно',top)
        if codes(text)!=codes(name):
            return Result(text,'Проверить код',top)
        if top==100:
            return Result(name,'Совпало написание',top)
        if top<94 or len(shape(text))<12:
            return Result(text,'Недостаточно сходства',top)
        # Do not replace a distinct known word (brand, color, etc.) by another.
        new=set(re.findall(r'[A-Za-zА-Яа-яЁё]{3,}',name))
        tokens={shape(t) for t in new}
        if any(shape(t) in self.words and shape(t) not in tokens
               for t in re.findall(r'[A-Za-zА-Яа-яЁё]{3,}',unroll(text))):
            return Result(text,'Проверить слово',top)
        return Result(name,'Предложение для проверки',top)
