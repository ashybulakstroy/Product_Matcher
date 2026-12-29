"""Read order and date from the paper above the first printed grid rule."""
import re

import cv2
import numpy as np
from .ocr.engine import read_line, read_full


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
    order = re.compile(r"(?:№|Тапсырыс).*?\d{8,}|(?:Тапсырыс|Заказ)\s*№\s*\d{6,}\b", re.I)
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
            if order.search(text) and re.search(r"\d{2}[./]\d{2}[./]20\d{2}",text):
                return text
    return "\n".join(line["text"] for line in read_full(roi))
