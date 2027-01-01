"""Receipt-wide thermal print gap detection and digit sampling."""
import cv2
import numpy as np
from pathlib import Path
from functools import lru_cache


@lru_cache(maxsize=1)
def load_weights():
    with np.load(Path(__file__).with_name('thermal_weights.npz'),allow_pickle=False) as data:
        return dict(data)


def recover_prices(image, mesh, crops, rows, targets, total, footer_attempts, vat_rate):
    """Commit a group of observed prices only after independent receipt validation."""
    from .e5_single_pass import math_confirms
    from .p1_numbers import parse_number
    from .p1_recovery import _recalculate

    gap = stripe(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), np.asarray(mesh)[:, 3])
    report = {'status': 'no_gap', 'gap': gap, 'prices': []}
    if not gap or gap[1] < .72:
        return report
    prices = read_prices({k: v for k, v in crops.items() if k in targets},
                         gap[0], load_weights())
    report.update(status='unconfirmed', prices=prices)
    accepted = {p['row_id']: p for p in prices
                if p['min_score'] >= .90 and p['templates'][:1] == [p['cnn']]}
    if len(accepted) != len(targets):
        return report
    trial = []
    for row in rows:
        p = accepted.get(row['row_id'])
        if p:
            old = row['cells']['price']
            if old.get('user_verified'):
                return report
            p['original_text'] = old.get('text')
            price = dict(old, text=p['text'], confidence=p['min_score'],
                         model_id='thermal_cnn', strategy='thermal_masked_math')
            row = dict(row, cells=dict(row['cells'], price=price))
            _recalculate(row)
        trial.append(row)
    first = prices[0]
    if math_confirms(trial, first['row_id'], 'price', first['text'],
                     printed_total=total, footer_attempts=footer_attempts,
                     vat_rate=vat_rate, parse=parse_number):
        rows[:] = trial
        report['status'] = 'accepted'
    return report


def review(im,grid,images,total):
    if grid['columns']!=4 or (0,'total') not in images:return
    gap=stripe(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),grid['cells'][3::4])
    if not gap or gap[1]<.72:return
    weights=load_weights()
    return dict(x=gap[0],width=180,score=gap[1],rules=gap[2],
                prices=read_prices(images,gap[0],weights),
                footer=footer_review(images[0,'total'],grid,gap[0],total,weights))


def stripe(gray, cells):
    # Sample perpendicular to each horizontal separator in the price column.
    profiles=[]
    for cell in cells:
        edge=np.asarray(cell[:9])
        x,y=[np.interp(np.linspace(0,8,180),np.arange(9),a) for a in edge.T]
        yy=y+np.arange(-5,6)[:,None]
        s=cv2.remap(gray,np.broadcast_to(x,yy.shape).astype('f'),yy.astype('f'),cv2.INTER_LINEAR).astype(float)
        ink=np.median(s,axis=0)-s.min(axis=0)
        level=np.median(ink[12:-12])
        if level>=5:
            profiles.append(np.clip(1-ink/level,-.4,1))
    if len(profiles)<3:
        return None
    scores=np.mean(profiles,axis=0)
    signal=np.convolve(scores,np.ones(4)/4,'same')
    i=int(signal[15:-15].argmax()+15)
    return i,round(float(signal[i]),3),len(profiles)


def plain_digits(image, *, strict=False):
    """Isolated integer digits in number and quantity cells, without currency."""
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    ink=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[1]
    components=cv2.connectedComponentsWithStats(ink)[2][1:]
    if strict:
        # Tiny clipped grid specks may sit on a distant crop boundary.
        # Keep every interior mark and anything near the digit baseline.
        if len(components)>1:
            x,y,w,h,area = components.T
            edge = (x==0)|(y==0)|(x+w==ink.shape[1])|(y+h==ink.shape[0])
            speck = edge & (area<=3) & (w<=3) & (h<=3)
            digits = components[~speck]
            if speck.any() and len(digits) and digits[:,3].min()>=16:
                far = ((x+w<=digits[:,0].min()-8) |
                       (x>=(digits[:,0]+digits[:,2]).max()+8) |
                       (y+h<=digits[:,1].min()-8))
                components = components[~(speck & far)]
        # Never silently drop punctuation, a sign, a border or a second line.
        if not 1 <= len(components) <= 7:
            return
        x,y,w,h,area = components[np.argsort(components[:,0])].T
        if (min(h) < 8 or min(h) < .78*max(h) or np.ptp(y) > .22*max(h)
                or min(w) < 2 or max(w/h) > .92 or min(area) < 12
                or min(x) == 0 or min(y) == 0 or max(x+w) >= ink.shape[1]
                or max(y+h) >= ink.shape[0] or np.any(x[1:] < (x+w)[:-1])):
            return
    for x,y,w,h,area in sorted(components,key=lambda c:c[0]):
        if h<8 or w<2 or area<12 or w>h or not x or not y or x+w>=ink.shape[1] or y+h>=ink.shape[0]:
            continue
        yield x, _digit_patch(ink, x, y, w, h)


def _digit_patch(ink, x, y, w, h):
    width=max(3,min(18,round(24*w/h)))
    patch=np.zeros((26,20),np.float32)
    left=(20-width)//2
    patch[1:25,left:left+width]=cv2.resize(ink[y:y+h,x:x+w],(width,24))/255
    return patch


def read_integers(images):
    """Batch isolated digits, leaving uncertain cells to the normal recognizer."""
    patches, spans = [], {}
    for key, image in images.items():
        start = len(patches)
        patches.extend(patch for _, patch in plain_digits(image, strict=True))
        if len(patches) > start:
            spans[key] = slice(start, len(patches))
    if not patches:
        return {}
    probs = predict(np.stack(patches), load_weights())
    results = {}
    for key, span in spans.items():
        digits = probs[span]
        confidence = float(digits.max(axis=1).min())
        if confidence >= .995:
            results[key] = (''.join(map(str, digits.argmax(axis=1))), confidence)
    return results


def total_patches(image):
    """Extract digits only when both decimal places and the tenge sign are visible."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    ink = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    height, width = ink.shape
    # Exclude grid fragments confined to the perimeter. Keep interior punctuation.
    margin = max(1, height // 12)
    parts = sorted((x,y,w,h) for x,y,w,h,area in cv2.connectedComponentsWithStats(ink)[2][1:]
                   if y+h > margin and y < height-margin and x+w > margin and x < width-margin
                   and not (h >= height*.85 and w <= height*.15 and (x==0 or x+w==width)))
    if not 5 <= len(parts) <= 13:
        return None
    integer, comma, cents, currency = parts[:-4], parts[-4], parts[-3:-1], parts[-1]
    x,y,w,h = currency
    cents_right = cents[-1][0] + cents[-1][2]
    if h < 10 or not .5*h <= w <= h or x - cents_right < .25*h:
        return None
    # A digit-only classifier otherwise interprets the currency sign as 1.
    sign = ink[y:y+h,x:x+w]
    if np.count_nonzero(sign[:h//3]) < .7*w*(h//3) or np.count_nonzero(sign[h//2:]) > .45*w*(h-h//2):
        return None
    _,cy,cw,ch = comma
    if not (cy >= y+.6*h and 1 <= cw <= .35*h and 1 <= ch <= .5*h):
        return None
    if any(a[0]+a[2] > b[0] for a,b in zip(parts,parts[1:])):
        return None
    digits = integer + cents
    if any(left == 0 or top == 0 or top+dh >= height or not 2 <= dw <= dh
           or abs(top-y) > .2*h or abs(dh-h) > .2*h for left,top,dw,dh in digits):
        return None
    return np.stack([_digit_patch(ink, *box) for box in digits])


@lru_cache(maxsize=1)
def footer_weights():
    with np.load(Path(__file__).with_name('footer_weights.npz'), allow_pickle=False) as weights:
        return dict(weights)


def footer_probs(patches, weights):
    x = patches.reshape(len(patches), 520)
    for layer in ('1', '3'):
        x = cv2.gemm(x, weights[layer+'.weight'], 1, None, 0, flags=cv2.GEMM_2_T)
        x += weights[layer+'.bias']
        if layer == '1':
            np.maximum(x, 0, out=x)
    p = np.exp(x - x.max(axis=1,keepdims=True))
    return p / p.sum(axis=1,keepdims=True)


def read_total(image):
    patches = total_patches(image)
    if patches is None:
        return None
    probs = footer_probs(patches, footer_weights())
    confidence = float(probs.max(1).min())
    digits = ''.join(map(str, probs.argmax(1)))
    if not confidence >= .995 or (len(digits)>3 and digits.startswith('0')):
        return None
    return dict(text=digits[:-2]+','+digits[-2:], confidence=confidence, model_id='footer_mlp')


def read_ordinal(image):
    """Read the printed digits without supplying the expected row number."""
    parts = list(plain_digits(image))
    if not 1 <= len(parts) <= 4:
        return None
    probs = predict(np.stack([patch for _, patch in parts]), load_weights())
    return dict(text=''.join(map(str, probs.argmax(axis=1))),
                confidence=float(probs.max(axis=1).min()), model_id='thermal_cnn')


def band(im):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY) if im.ndim==3 else im
    a=cv2.resize(gray,(180,round(180*len(gray)/gray.shape[1])),interpolation=cv2.INTER_CUBIC)
    a=a[5:-5].astype('f')
    if len(a)<8:return
    a[:,:4]=a[:,-4:]=np.median(a)
    bg=np.percentile(a,75)
    ink=np.clip((bg-a)/max(12,bg-np.percentile(a,1)),0,1)
    y=np.flatnonzero((ink>.36).sum(1)>=3)
    if len(y)<7:return
    y=max(np.split(y,np.where(np.diff(y)>3)[0]+1),key=len)
    ink=ink[y[0]:y[-1]+1]
    xs=np.flatnonzero(ink.max(0)>.4)
    if not 10<=len(ink)<=39 or len(xs)<4:return
    return ink,xs


def slots(im):
    """Monospaced receipt prices. Anchor at the currency gap, not OCR length."""
    result=band(im)
    if result is None:return []
    ink,xs=result
    groups=[q for q in np.split(xs,np.where(np.diff(xs)>1)[0]+1) if len(q)>1]
    if len(groups)<2:return []
    symbol=groups[-1]
    if not 12<=len(symbol)<=27 or symbol[0]-groups[-2][-1]<6:return []
    last=int(symbol[0])-21
    first=int(groups[0][0])
    count=round((last-first-7)/20)+1
    if not 1<=count<=7:return []
    return [(x,cv2.resize(ink[:,x-10:x+10],(20,26),interpolation=cv2.INTER_LINEAR))
            for x in range(last-20*(count-1),last+1,20) if x>=10]


def predict(x,weights):
    # Two valid convolutions and max-pools, identical to the training network.
    a=x[:,None].astype('f')
    for i in (0,3):
        w=weights[f'{i}.weight']
        windows=np.lib.stride_tricks.sliding_window_view(a,(3,3),axis=(2,3))
        a=np.einsum('bihwxy,oixy->bohw',windows,w,optimize=True)
        a=np.maximum(a+weights[f'{i}.bias'][None,:,None,None],0)
        b,c,h,w=a.shape
        a=a[:,:,:h//2*2,:w//2*2].reshape(b,c,h//2,2,w//2,2).max(axis=(3,5))
    z=a.reshape(len(a),-1)@weights['7.weight'].T+weights['7.bias']
    probs=np.exp(z-z.max(axis=1,keepdims=True))
    return probs/probs.sum(1,keepdims=True)


def masked_rank(a,center,templates):
    """Compare only observed strokes, allowing one pixel of registration error."""
    visible=np.abs(np.arange(20)-center)>3
    sample=a>.44
    if (sample & visible).sum()<10:return []
    distances=[]
    for digit,t in enumerate(templates):
        options=[]
        for dx in (-1,0,1):
            ref=np.roll(t,dx,axis=1)>.45
            ref[:, :max(0,dx)]=False
            if dx<0:ref[:,dx:]=False
            obs=sample & visible
            ref &= visible
            diff=np.abs(a-np.roll(t,dx,axis=1))[:,visible].mean()
            def chamfer(src,dst):
                return cv2.distanceTransform((~dst).astype('uint8'),cv2.DIST_L2,3)[src].mean() if src.any() and dst.any() else 10
            options.append(diff+.06*(chamfer(obs,ref)+chamfer(ref,obs)))
        distances.append(float(min(options)))
    return np.argsort(distances).tolist()


def read_prices(images, gap, weights):
    result=[]
    for (j,k),image in images.items():
        if k!='price':continue
        parts=slots(image)
        if not parts:continue
        i=min(range(len(parts)),key=lambda i:abs(parts[i][0]-gap))
        x,a=parts[i]
        if abs(x-gap)>11:continue
        probs=predict(np.stack([v for _,v in parts]),weights)
        ranks=masked_rank(a,gap-x+10,weights['templates'])
        digits=probs.argmax(1)
        result.append(dict(row_id=j,field=k,text=''.join(map(str,digits)),index=i,
                           cnn=int(digits[i]),templates=ranks[:3],
                           min_score=float(probs.max(1).min())))
    return result


def footer_slots(im):
    """Find the three integer digits before a visible decimal comma and two cents."""
    if im.ndim==3:im=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    a=cv2.resize(im,(360,48),interpolation=cv2.INTER_CUBIC)[5:-5]
    b=cv2.threshold(a,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)[1]
    xs=np.flatnonzero(b.max(0))
    chunks=np.split(xs,np.where(np.diff(xs)>1)[0]+1)
    for i,q in enumerate(chunks):
        if not len(q) or not 235<=q[0]<=275 or not 2<=len(q)<=10:continue
        yy=np.flatnonzero(b[:,q].max(1))
        if yy.min()<15 or len(chunks)-i<4:continue
        x=int(q.mean())
        if any(b[:,x+dx-8:x+dx+8].sum()<255*30 for dx in (18,43)):continue
        ink=np.clip((np.percentile(a,75)-a.astype('f'))/max(15,np.percentile(a,75)-np.percentile(a,2)),0,1)
        return [(u,cv2.resize(ink[:,u-12:u+12],(20,26)).astype('f')) for u in (x-67,x-42,x-17)]
    return []


def footer_review(im,grid,gap,total,weights):
    import re
    parts=footer_slots(im)
    top=np.array(grid['total_row']['amount'])
    top=top[:len(top)//2]
    edge=np.array(grid['cells'][-1])[16:25][::-1]
    if not parts or top[-1,0]-top[0,0]<30:return
    x=np.interp(gap,np.linspace(0,179,9),edge[:,0])
    pos=(x-top[0,0])*360/(top[-1,0]-top[0,0])
    i=min(range(3),key=lambda j:abs(parts[j][0]-pos))
    u,a=parts[i]
    if abs(u-pos)>13:return
    ranks=masked_rank(a,10+(pos-u)*20/24,weights['footer'])
    if not ranks:return
    match=re.fullmatch(r'(\d{3,})[.,](\d{2})[тТtT₸]?',re.sub(r'\s+','',total or ''))
    return dict(position=i-3,digits=ranks[:3],observed=match[1][i-3] if match else None)
