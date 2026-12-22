"""Additional price observations on immutable Grid Maker cells."""
from copy import deepcopy
import cv2
import numpy as np


def price_band(image):
    """Find a single text band and confirm a separated T-shaped suffix."""
    from App.ocr.price_currency_preocr import split_rim_safe
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if min(h, w) < 14:
        return None
    mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    # Suppress border fragments in the detection mask only.
    mask[:, :2] = mask[:, -2:] = 0
    mask[:3] = mask[-3:] = 0
    active = np.flatnonzero((mask > 0).sum(axis=1) >= 3)
    if not len(active):
        return None
    bands = [b for b in np.split(active, np.where(np.diff(active)>3)[0]+1)
             if len(b) >= 5]
    if len(bands) != 1:
        return None
    y, bottom = int(bands[0][0]), int(bands[0][-1])+1
    y, bottom = max(3,y-2), min(h-3,bottom+2)
    xs = np.flatnonzero((mask[y:bottom]>0).sum(axis=0)>=1)
    if len(xs) and xs[-1]==w-3 and (mask[y:bottom,-3]>0).sum()<=3 and not mask[y:bottom,-4].any():
        xs=xs[:-1]
    if len(xs)<6 or xs[0]<=2:
        return None
    x, right = int(xs[0]), int(xs[-1])+1
    band = cv2.copyMakeBorder(image[y:bottom,x:right],4,4,4,4,cv2.BORDER_CONSTANT,
                              value=tuple(map(float,np.median(image[y:bottom],axis=(0,1)))))
    digits, evidence, _ = split_rim_safe(band)
    if not evidence:
        return None
    return digits, [x,y,right,bottom], evidence


def add_price_observations(jobs, receipt, rows, book):
    from App.ocr.e5_tesseract import recover_with_tesseract
    from App.ocr.engine import read_line
    from App.ocr.p1_numbers import parse_number

    prices = {(c.row_id,'price'):c.image for c in jobs if c.column_id=='price'}
    fractional, suspect, observations = [], [], []
    for original, retry in zip(receipt['rows'],rows):
        j = original['row_id']
        key = (j,'price')
        values = [parse_number(r['cells']['price']['text']) for r in (original,retry)]
        if any(v is not None and v.is_finite() and v != v.to_integral_value() for v in values):
            fractional.append(key)
        elif any(v is None or str(v).endswith('7') for v in values):
            suspect.append(key)
        band = price_band(prices[key])
        if band is None:
            continue
        digits, box, evidence = band
        raw = read_line(digits)
        if raw and raw.get('text'):
            observations.append(dict(row_id=j,field='price',text=raw['text'],
                                     confidence=raw.get('confidence'),band=box,
                                     evidence=evidence,path='price_band'))
            book.add(j,'price',raw['text'],raw.get('confidence'),'price_band')
    targets = fractional + suspect
    e5 = recover_with_tesseract(deepcopy(rows),prices,{},accept_invalid=False,
                                force_keys=targets,integer_price_keys=fractional,
                                max_cells=len(targets)) if targets else dict(status='not_needed',candidates=[])
    for c in e5['candidates']:
        book.add(c['row_id'],'price',c['text'],None,'e5_'+c['variant'],model=c['model'])
    return dict(fractional=fractional,observations=observations,tesseract=e5)
