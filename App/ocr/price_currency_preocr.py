"""Second, conservative image-only pass for price suffixes; no OCR calls."""
from time import perf_counter
import cv2
import numpy as np


def split_rim_safe(image):
    """Return (original pixel crop, evidence or None, reason).

    Ignore isolated outer rules in the detection mask only. Merge fragmented
    trailing glyphs, require a centered narrow stem with an asymmetric top arm,
    and refuse ambiguous/multiline cells rather than sacrifice actual digits.
    """
    if image is None or not image.size or image.ndim not in (2,3):
        return image, None, 'empty'
    h,w=image.shape[:2]
    if min(h,w)<12 or h*w>160000:
        return image,None,'size_guard'
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY) if image.ndim==3 else image
    _,ink=cv2.threshold(gray,0,255,cv2.THRESH_BINARY_INV|cv2.THRESH_OTSU)
    ink[np.count_nonzero(ink,axis=1)>w*.94,:]=0
    ink[:,np.count_nonzero(ink,axis=0)>h*.94]=0
    n,labels,stats,_=cv2.connectedComponentsWithStats(ink)
    interior=[int(ch) for x,y,cw,ch,area in stats[1:] if x>=3 and x+cw<=w-3 and area>=8 and ch>=6 and .15<=cw/ch<=2 and ch<h*.9]
    if not interior:
        return image,None,'no_reference_glyphs'
    baseline=float(np.median(interior))
    removed=[]
    for i,(x,y,cw,ch,area) in enumerate(stats[1:],1):
        at_rim=x<=1 or x+cw>=w-1 or y<=1 or y+ch>=h-1
        rim=(x<=1 or x+cw>=w-1) and cw<=2 and (ch>=2*baseline or ch<=.4*baseline)
        rule=(y<=1 or y+ch>=h-1) and ch<=2 and cw>=2
        rule_fragment=at_rim and max(cw,ch)>=1.5*baseline and area<.18*cw*ch
        if rim or rule or rule_fragment or area<3:
            ink[labels==i]=0
            if rim or rule or rule_fragment:removed.append([int(x),int(y),int(cw),int(ch)])
    edges=np.diff(np.r_[False,np.any(ink,axis=0),False].astype(np.int8))
    groups=list(zip(np.flatnonzero(edges==1),np.flatnonzero(edges==-1)))
    if len(groups)<2:return image,None,'no_separated_suffix'
    heights=[]
    for a,b in groups:
        yy=np.flatnonzero(np.any(ink[:,a:b],axis=1))
        heights.append(int(yy[-1]-yy[0]+1) if len(yy) else 0)
    glyph_like=[ch for (a,b),ch in zip(groups,heights) if ch>=6 and .35<=(b-a)/ch<=1.2 and a>2 and b<w-2]
    ref=float(np.median(glyph_like)) if glyph_like else baseline
    digit_groups=[(int(a),int(b)) for (a,b),ch in zip(groups,heights)
                  if .7*ref<=ch<=1.3*ref and .35<=(b-a)/ch<=1.2 and a<groups[-1][0]]
    if not digit_groups:return image,None,'no_digit_groups'
    left=min(int(a) for a,b in groups if a>=digit_groups[-1][1]); right=int(groups[-1][1])
    gap=left-digit_groups[-1][1]; ys=np.flatnonzero(np.any(ink[:,left:right],axis=1))
    if not len(ys):return image,None,'empty_suffix'
    top,bottom=int(ys[0]),int(ys[-1])+1; glyph=ink[top:bottom,left:right]>0; gh,gw=glyph.shape
    if not (gh>=6 and gw>=4 and .35<=gw/gh<=1.2 and .65*ref<=gh<=1.4*ref and gap>=max(2,gh*.15)):
        return image,None,'suffix_geometry'
    upper=glyph[:max(2,round(gh*.4))]; lower=glyph[round(gh*.45):]; widths=lower.sum(axis=1)
    if len(widths)<3 or np.any(widths==0) or np.max(widths)>gw*.35:
        return image,None,'not_t_bar_stem'
    if any(np.count_nonzero(np.diff(np.r_[False,row,False].astype(np.int8))==1)!=1 for row in lower):
        return image,None,'not_single_stem'
    centers=np.array([np.flatnonzero(row).mean() for row in lower])
    if centers.std()>gw*.10 or not gw*.35<=centers.mean()<=gw*.65 or abs(centers[0]-centers[-1])>gw*.15:
        return image,None,'stem_not_centered'
    upper_ink=upper.sum(axis=1)
    if np.count_nonzero(upper_ink>=gw*.35)<2 or np.max(upper_ink)>gw*.80 or np.count_nonzero(upper)>.45*upper.size:
        return image,None,'not_t_bar_stem'
    digit_count=0
    for a,b in groups:
        if a>=left:continue
        yy=np.flatnonzero(np.any(ink[:,a:b],axis=1))
        if not len(yy):continue
        ht=int(yy[-1]-yy[0]+1)
        if ht<gh*.5:continue
        if ht>gh*1.7 or yy[0]<top-gh*.5 or yy[-1]>=bottom+gh*.5:
            return image,None,'ambiguous_digit_band'
        digit_count+=max(1,round((b-a)/gw))
    if not digit_count or np.count_nonzero(ink[:,:left])<8:return image,None,'no_digits'
    for i,(x,y,cw,ch,area) in enumerate(stats[1:],1):
        if area<3 or [int(x),int(y),int(cw),int(ch)] in removed:continue
        if x<left<x+cw:return image,None,'cut_crosses_ink'
        if x>=left and (x+cw>right or y<top or y+ch>bottom):return image,None,'extra_suffix_ink'
    return image[:,:left].copy(), {'symbol':'₸','strategy':'separate_t_shape_rim_safe_v3','numeric_glyph_count':digit_count,'bbox':[left,top,right,bottom],'ignored_rim_rules':removed}, 'excluded'


def fallback_currency(image, cropped, currency):
    """Keep the established algorithm first; fallback only when it failed."""
    if currency is not None:return cropped,currency,'excluded_existing'
    return split_rim_safe(image)




