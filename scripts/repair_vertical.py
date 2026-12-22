"""Second pass on confirmed rails. Leave clipped grids to the stock solver."""
from fast_receipt_grid import grid,pipeline,cv2,np

def repair(im,e,fragmented):
    roi,edges=pipeline.area_for_table(im,dict(xyxy=e))
    x,y,u,v=roi
    if edges or (e[3]-e[1])<.215*(e[2]-e[0]):return
    if not .23<(v-y)/(u-x)<4.6:return
    crop=im[y:v,x:u]
    width=440 if (v-y)<.45*(u-x) else 600
    gray=cv2.resize(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),(width,round(width*(v-y)/(u-x))))
    ink=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,17,6)
    ink[:,:max(0,round((e[0]-x)*width/(u-x))-4)]=0
    ink[:,round((e[2]-x)*width/(u-x))+4:]=0
    def stroke(a,n):
        a=cv2.dilate(a,np.ones((3,1),np.uint8))
        a=cv2.morphologyEx(a,cv2.MORPH_CLOSE,np.ones((1,4),np.uint8))
        return cv2.morphologyEx(a,cv2.MORPH_OPEN,np.ones((1,n),np.uint8))
    vert=stroke(ink.T.copy(),32).T
    hor=stroke(ink,26)
    if fragmented:
        # Preserve thin sloping rules by testing local directions separately.
        src=cv2.dilate(ink,np.ones((3,1),np.uint8))
        src=cv2.morphologyEx(src,cv2.MORPH_CLOSE,np.ones((1,3),np.uint8))
        for dy in (-4,-2,2,4):
            kernel=np.zeros((5,31),np.uint8)
            cv2.line(kernel,(0,2-dy//2),(30,2+dy//2),1)
            hor |= cv2.morphologyEx(src,cv2.MORPH_OPEN,kernel)
    elif width==440:
        hor=stroke(cv2.dilate(ink,np.ones((3,1),np.uint8)),36)
    hor[vert!=0]=0
    shape=gray.shape
    vertical=grid.mask_rules(vert!=0,1)
    horizontal=grid.mask_rules(hor!=0,0)
    fit=grid.select_rules(horizontal,vertical,shape,set(edges))
    if not fit or len(fit[1])!=5:return
    rows,rails,center,error=fit
    for rule in rows+rails:rule.source=rule.source.replace('unet_mask','morphology')
    rows,rails=grid.refine(crop,0,shape,rows,rails)
    rows=grid.recover_rows(crop,0,shape,rows,rails)
    gaps=np.diff([r.at(center) for r in rows])
    # A tall item may contain wrapped text. Require extra evidence before
    # accepting a gap that might be two merged products.
    if len(gaps)>4 and gaps.max()>1.75*np.median(gaps):
        if fragmented or gaps.max()>2.4*np.median(gaps):return
    result=pipeline.blank_result()
    result.update(roi=roi,route='geometry',receipt_length='unknown')
    pipeline._finalize_grid(result,rows,rails,shape,roi,0,error,edges)
    if result['state']!='candidate_supported':return
    if fragmented and result['min_row_support']<.50:return
    pts=np.array(result['cells']).reshape(-1,2)
    limits=np.array([pts[:,1].min(),pts[:,1].max()])
    if max(abs(limits-e[[1,3]]))>.55*np.diff(limits)[0]/result['row_count']:return
    result['total_row']=pipeline.total_row(im,result)
    if result['total_row']['state']=='boxed_candidate':return result
