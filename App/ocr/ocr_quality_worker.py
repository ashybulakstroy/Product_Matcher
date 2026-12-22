"""Runs under OCR2 Python. No changes to OCR2 sources or saved receipts."""
import sys,json,base64,html,re,traceback
from decimal import Decimal
from copy import deepcopy
from pathlib import Path
from collections import Counter
root,out=map(Path,sys.argv[1:])
sys.path.insert(0,str(root))
import cv2
import numpy as np
from App.ocr.p1_batch import BatchCell,read_batches
from App.ocr.engine import read_line
from App.ocr.numeric_roi import crop_numeric_ink
from App.ocr.p1_numbers import parse_number
from App.ocr.experiment_manual import apply_user_receipt
from App.ocr.e4_math_target import select_math_targets


def crop(im,poly,footer=False):
    p=np.asarray(poly,float)
    if footer:
        top,bottom=np.split(p,2)
        bottom=bottom[::-1]
        left,right=np.stack((top[0],bottom[0])),np.stack((top[-1],bottom[-1]))
    else:
        if p.shape!=(32,2):
            raise ValueError('Expected 32 polygon points')
        top,right,bottom,left=p[:9],p[8:17],p[16:25][::-1],np.vstack((p[24:],p[0]))[::-1]
    w=max(5,round(np.linalg.norm(top[-1]-top[0])))
    h=max(5,round(np.linalg.norm(left[-1]-left[0])))
    def sample(edge,n):
        d=np.r_[0,np.cumsum(np.linalg.norm(np.diff(edge,axis=0),axis=1))]
        return np.stack([np.interp(np.linspace(0,d[-1],n),d,v) for v in edge.T],axis=1)
    u=np.linspace(0,1,w)[None,:,None]
    v=np.linspace(0,1,h)[:,None,None]
    xy=(1-v)*sample(top,w)+v*sample(bottom,w)
    for edge,weight in [(left,1-u),(right,u)]:
        xy+=weight*(sample(edge,h)[:,None,:]-((1-v)*edge[0]+v*edge[-1]))
    img=cv2.remap(im,xy.astype('f'),None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    return img


def overview(im,r):
    # Separate preview only. Never draw on the OCR input.
    preview=im.copy()
    polygons=[np.rint(p).astype(np.int32) for p in r['cells']+([r['total_row']['amount']] if (r['total_row'] or {}).get('amount') else [])]
    cv2.polylines(preview,polygons,True,(0,0,255),1,cv2.LINE_AA)
    return base64.b64encode(cv2.imencode('.jpg',preview,[cv2.IMWRITE_JPEG_QUALITY,90])[1]).decode()


def line(img):
    return read_line(img) or dict(text='',confidence=0)


def adaptive_region(image, margin):
    # Only the detector sees a masked copy. OCR sees original pixels.
    probe=image.copy()
    bg=np.median(probe,axis=(0,1))
    probe[:margin]=probe[-margin:]=bg
    probe[:,:margin]=probe[:,-margin:]=bg
    roi,info=crop_numeric_ink(probe)
    x,y=map(int,info.get('offset',(0,0)))
    h,w=roi.shape[:2]
    return image[y:y+h,x:x+w].copy(),[x,y,w,h]


def adaptive_read(images,missing,footer,book):
    from App.ocr.p1_batch import read_cells
    from App.ocr.engine import inference_lane
    observations=[]
    for margin in (1,2,3):
        cells=[]
        boxes={}
        for j,k in missing:
            pic,boxes[j,k]=adaptive_region(images[j,k],margin)
            cells.append(BatchCell(pic,j,k,(0,0),[0,0,pic.shape[1],pic.shape[0]]))
        if cells:
            with inference_lane('table_numeric'):
                values,_=read_cells(cells)
            for j,k in missing:
                raw=values[j,k]
                book.add(j,k,raw['text'],raw.get('confidence'),f'adaptive_{margin}')
                observations.append(dict(row_id=j,field=k,margin=margin,box=boxes[j,k],text=raw['text']))
        if footer:
            pic,box=adaptive_region(images[0,'total'],margin)
            raw=line(crop_numeric_ink(pic)[0])
            book.add_footer(raw['text'],raw.get('confidence'),f'adaptive_{margin}')
            observations.append(dict(row_id=0,field='total',margin=margin,box=box,text=raw['text']))
    return observations


def second_pass(jobs,receipt,images,missing,thermal):
    """GridMesh_RapidOCR e8ebfd6 numeric path, using shared OCR2 APIs."""
    from App.ocr.p1_batch import read_cells
    from App.ocr.engine import inference_lane
    from App.pipeline import collect_v5_candidates
    from App.ocr.experiment_matrix import CandidateBook, solve_matrix
    from App.ocr.experiment_vat import seed_printed_vat

    rows=deepcopy(receipt['rows'])
    with inference_lane('table_numeric'):
        values,_=read_cells(jobs)
    for row in rows:
        for field in row['cells']:
            raw=values[row['row_id'],field]
            row['cells'][field]={k:raw.get(k) for k in ('text','confidence')}
    book=CandidateBook.from_receipt(rows,{},{},receipt['total'])
    obs=collect_v5_candidates({(c.row_id,c.column_id):c.image for c in jobs})
    for x in obs['observations']:
        book.add(x['row_id'],x['field'],x['text'],x['confidence'],
                 x.get('path','v5_numeric_candidate'))
    seed_printed_vat(rows,book)
    matrix=solve_matrix(rows,book,Decimal(receipt['vat']['rate_percent']))
    result=dict(status=matrix['status'],rows=rows,observations=obs['observations'],
                errors=obs['errors'],matrix=matrix)
    if not obs['errors'] and matrix['status'] in ('no_solution','insufficient_candidates'):
        from price_review import add_price_observations
        result['initial_matrix']=matrix
        for row in receipt['rows']:
            for field,c in row['cells'].items():
                book.add(row['row_id'],field,c['text'],c.get('confidence'),'primary_batch')
        result['price_review']=add_price_observations(jobs,receipt,rows,book)
        matrix=solve_matrix(rows,book,Decimal(receipt['vat']['rate_percent']))
        result.update(matrix=matrix,status=matrix['status'])
    footer=parse_number(receipt['total']) is None
    if (missing or footer) and not obs['errors'] and matrix['status'] in ('no_solution','insufficient_candidates'):
        result['before_adaptive']=matrix['status']
        result['adaptive']=adaptive_read(images,missing,footer,book)
        matrix=solve_matrix(rows,book,Decimal(receipt['vat']['rate_percent']))
        result.update(matrix=matrix,status=matrix['status'])
    if thermal and not obs['errors'] and matrix['status'] in ('no_solution','insufficient_candidates'):
        result['before_thermal']=matrix['status']
        for item in thermal['prices']:
            if item['min_score']>=.90 and item['templates'][:1]==[item['cnn']]:
                book.add(item['row_id'],'price',item['text'],None,'thermal_masked',model='thermal_cnn')
        matrix=solve_matrix(rows,book,Decimal(receipt['vat']['rate_percent']))
        result.update(matrix=matrix,status=matrix['status'])
    if obs['errors']:
        result['status']='error'
    elif matrix['status']=='unique_math_match':
        selected=deepcopy(receipt)
        solution,=matrix['solutions']
        if footer:
            selected['total']=solution['footer']
        by_id={a['row_id']:a for a in solution['assignments']}
        for row in selected['rows']:
            for field in row['cells']:
                row['cells'][field]=dict(text=by_id[row['row_id']][field])
        check=apply_user_receipt(selected,selected)
        if check['math_match']:
            result['verified']=check
        else:
            result['status']='unconfirmed'
    return result


def evaluate(r):
    if not r.get('cells'):
        return dict(status='grid_'+str(r['state']))
    columns=r['columns']
    if columns not in (4,6):
        return dict(status='unsupported_layout')
    fields=([(2,'quantity'),(3,'price')] if columns==4 else
            [(4,'quantity'),(3,'price'),(5,'printed_total')])
    amount=(r['total_row'] or {}).get('amount')
    first=r.get('header_rows')
    first=1 if first is None else first
    im=cv2.imdecode(np.fromfile(r['files'][0],np.uint8),1)
    assert im is not None and len(r['cells'])==columns*r['row_count'] and r['row_count']>first
    jobs=[]
    images={}
    for j in range(first,r['row_count']):
        for col,field in fields:
            pic=crop(im,r['cells'][columns*j+col])
            images[j,field]=pic
            jobs.append(BatchCell(pic,j,field,(0,0),[0,0,pic.shape[1],pic.shape[0]]))
    values,_=read_batches(jobs,unlimited_roi=True)
    label=crop(im,r['cells'][1-columns])
    vat_label=line(label)['text']
    vat=re.search(r'(?:НДС|HДC|ҚҚС|НДC|HДС|VAT)',vat_label.upper())
    rate=re.search(r'(\d{1,2})\s*%',vat_label)
    items=[]
    for j in range(first,r['row_count']):
        cells={}
        for _,field in fields:
            raw=values[j,field]
            cells[field]={k:raw.get(k) for k in ('text','confidence')}
        items.append(dict(row_id=j,kind='tax' if j==r['row_count']-1 and vat else 'product',cells=cells))
    if amount:
        images[0,'total']=crop(im,amount,True)
    images[0,'label']=label
    total=line(crop_numeric_ink(images[0,'total'])[0])['text'] if amount else ''
    receipt=dict(rows=items,total=total,vat=dict(rate_percent=rate[1] if rate and vat else '16'))
    check=apply_user_receipt(receipt,receipt)
    missing=[(row['row_id'],k) for row in items for k,c in row['cells'].items() if parse_number(c['text']) is None]
    status=('no_footer' if not amount else 'incomplete' if missing or parse_number(total) is None else
            'match' if check['math_match'] else 'mismatch')
    targets=select_math_targets(items,total) if status=='mismatch' else []
    retry=None
    from thermal_digits import review
    thermal=review(im,r,images,total)
    if status in ('mismatch','incomplete'):
        try:
            retry=second_pass(jobs,receipt,images,missing,thermal)
        except Exception as exc:
            traceback.print_exc()
            retry=dict(status='error',error=str(exc))
    final='recovered' if retry and retry.get('verified') else status
    return dict(preview=overview(im,r),status=status,final_status=final,second_pass=retry,thermal=thermal,rows=check['rows'],total=total,computed=check['computed_total'] if not missing else None,
                missing=missing,targets=targets,vat_label=vat_label,vat=check['vat'],
                crops={f'{j}_{k}':base64.b64encode(cv2.imencode('.png',pic)[1]).decode()
                       for (j,k),pic in images.items()})


def run():
    results=[]
    for n,r in enumerate(json.loads((out/'grids.json').read_text(encoding='utf8')),1):
        try:
            result=evaluate(r)
        except Exception as exc:
            traceback.print_exc()
            result=dict(status='error',error=str(exc))
        result.update(grid_state=r['state'],reasons=r.get('reasons'),header_rows=r.get('header_rows'),id=r['id'] if r['id'] is not None else n,file=r['files'][0])
        results.append(result)
        if n%20==0 or n<=4:print(n,result['status'],result.get('total'),result.get('computed'),flush=True)
    (out/'quality.json').write_text(json.dumps(results,default=str,ensure_ascii=False),encoding='utf8')
    print('Primary',Counter(x['status'] for x in results))
    print('Final',Counter(x.get('final_status',x['status']) for x in results))


if __name__=='__main__':
    run()
