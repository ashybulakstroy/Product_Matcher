"""Confirm a printed diameter mark from two diagonal counters in the same glyph."""
import re
import cv2
import numpy as np

TOKEN = re.compile(r'(?<![\w.,])(?:[0OОоo](?=\s*\d)|[ОO0]З(?!\w))')


def marks(gray):
    mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)[1]
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return
    for i, (_, _, child, parent) in enumerate(hierarchy[0]):
        if parent >= 0 or child < 0:
            continue
        x,y,w,h = cv2.boundingRect(contours[i])
        if h < 10 or not .67 <= w/h <= 1.22:
            continue
        holes = []
        while child >= 0:
            m = cv2.moments(contours[child])
            if .065*w*h < m['m00'] < .43*w*h:
                holes.append((m['m10']/m['m00'], m['m01']/m['m00']))
            child = hierarchy[0,child,0]
        if len(holes) != 2:
            continue
        (l,t),(r,b) = sorted(holes)
        if not (.14 < (r-l)/w < .53 and .14 < (b-t)/h < .53):
            continue
        # The dark diagonal must cross the centre, unlike a normal zero or 8.
        u = np.linspace(.27,.73,11)
        if (mask[y+np.int32(h*(1-u)),x+np.int32(w*u)] > 0).mean() >= .63:
            yield x+w/2


def diameter(cell, image):
    text = cell['text']
    if not TOKEN.search(text) or len(cell.get('bbox') or [])!=4:
        return text
    left, top, _, _ = cell['bbox']
    for block in cell.get('blocks', []):
        line = block.get('text','')
        candidates = list(TOKEN.finditer(line))
        box = block.get('bbox', [])
        if len(candidates) != 1 or len(box)!=4 or not isinstance(box[0], (int,float)):
            continue
        x,y,u,v = map(int,box)
        crop = image[max(0,y-top):v-top,max(0,x-left):u-left]
        if not crop.size:
            continue
        gray = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY) if crop.ndim==3 else crop
        positions = list(marks(gray))
        m = candidates[0]
        if len(positions)!=1 or abs(positions[0]/gray.shape[1]-(m.start()+.5)/len(line)) > .13:
            continue
        # Match the token to its original line even after joining wrapped names.
        if text.count(line.strip())==1:
            pos = text.index(line.strip()) + m.start() - (len(line)-len(line.lstrip()))
        elif len(list(TOKEN.finditer(text)))==1 and TOKEN.search(text).group()==m.group():
            pos = TOKEN.search(text).start()
        else:
            continue
        if pos < 0 or not TOKEN.match(text,pos) or TOKEN.match(text,pos).group()!=m.group():
            continue
        text = text[:pos] + ('Ø3' if len(m.group())==2 else 'Ø') + text[pos+len(m.group()):]
    return text


