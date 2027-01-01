"""Read order and date from the paper above the first printed grid rule."""
from datetime import date as _date
import re

import cv2
import numpy as np
from .ocr.engine import read_line, read_full


ORDER = re.compile(r"(?:№|Тапсырыс).*?\d{8,}|(?:Тапсырыс|Заказ)\s*№\s*\d{6,}\b", re.I)
ORDER_FIELD = re.compile(r"(?:тапсырыс|заказ|№|\bno\b|\bne\b)[^\d\n]{0,15}(\d{6,})", re.I)
DATE_HINT = re.compile(r"(?<!\d)(?:\d{1,2}\s*[./]\s*\d{1,2}\s*[./]\s*20\d{2}|\d{1,2}\s+\d{1,2}\s*[./]\s*20\d{2}|\d{4}\s*[./]\s*20\d{2})(?!\d)")
DATE_PATTERNS = (
    re.compile(r"(?<!\d)(\d{1,2})\s*[./]\s*(\d{1,2})\s*[./]\s*(20\d{2})(?!\d)"),
    re.compile(r"(?<!\d)(\d{1,2})\s+(\d{1,2})\s*[./]\s*(20\d{2})(?!\d)"),
    re.compile(r"(?<!\d)(\d{2})(\d{2})\s*[./]\s*(20\d{2})(?!\d)"),
)


def parse_order(text):
    match = ORDER_FIELD.search(text or "")
    return match.group(1) if match else ""


def parse_date(text):
    for pattern in DATE_PATTERNS:
        for match in pattern.finditer(text or ""):
            day, month, year = (int(match.group(i)) for i in (1, 2, 3))
            try:
                _date(year, month, day)
            except ValueError:
                continue
            return f"{day:02d}.{month:02d}.{year}"
    return ""


def _header_bands(ys, gap):
    return [(int(b[0]), int(b[-1])+1)
            for b in np.split(ys, np.where(np.diff(ys)>gap)[0]+1)
            if 13 <= len(b) <= 45 and b[-1] < 306][-5:]


def header_text(image, grid):
    left, right = grid[0, 0], grid[-1, 8]
    delta = (right-left)/640.
    top = left + 320*np.array([delta[1], -delta[0]])
    transform = cv2.getAffineTransform(np.float32([top,left,right]),
                                       np.float32([[0,0],[0,320],[640,320]]))
    roi = cv2.warpAffine(image,transform,(640,320),borderValue=(255,255,255))
    gray = cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                               cv2.THRESH_BINARY_INV,31,18)>0
    ys = np.flatnonzero(ink[:,15:-15].sum(axis=1)>13)
    lines = {}
    # Six-digit orders are valid too. Require the printed label for short IDs.
    order = ORDER
    def read_band(y, end):
        texts = []
        cols=np.flatnonzero(ink[y:end].sum(axis=0)>=3)
        runs=[a for a in np.split(cols,np.where(np.diff(cols)>55)[0]+1) if len(a)>50]
        for run in runs:
            width=run[-1]-run[0]
            if not (285<width<535 or (112<width<215 and run[0]<90)):
                continue
            crop=roi[max(0,y-5):end+5,max(0,run[0]-6):run[-1]+7]
            item=read_line(crop)
            if item:
                texts.append(item["text"])
        return texts

    # Keep the original segmentation first. Only read newly joined fragments
    # on the second pass; unchanged lines reuse their first OCR result.
    for gap in (4, 5):
        parts = []
        for band in _header_bands(ys, gap):
            if band not in lines:
                lines[band] = read_band(*band)
            parts.extend(lines[band])
            text = "\n".join(parts)
            if order.search(text) and DATE_HINT.search(text):
                return text
        # A printed order label is enough to accept the band pass. The date
        # may be occluded or read without separators; avoid a slow full-ROI
        # fallback only because the date did not match a strict pattern.
        text = "\n".join(parts)
        if order.search(text):
            return text
    # On a curled receipt the centered order and left-aligned date may
    # overlap vertically. Separate their projections before full detection.
    def region_bands(left, right):
        active = np.flatnonzero(ink[:,left:right].sum(axis=1)>16)
        return [(y,end) for y,end in _header_bands(active,3)
                if y>=60 and 16<=end-y<=45]

    dates = region_bands(10,220)
    for y,end in reversed(region_bands(125,530)):
        adjacent = [(a,b) for a,b in dates if -8<=a-end<=24 and b>end]
        if len(adjacent)!=1:
            continue
        label = read_line(roi[y-5:end+5,125:530]) or {}
        title = label.get('text') or ''
        if (label.get('confidence',0)>=.90 and parse_order(title)
                and ORDER.search(title)):
            a,b = adjacent[0]
            stamp = read_line(roi[a-5:b+5,10:220]) or {}
            if stamp.get('confidence',0)>=.90 and parse_date(stamp.get('text') or ''):
                return title+'\n'+stamp['text']
        break
    return "\n".join(line["text"] for line in read_full(roi))
