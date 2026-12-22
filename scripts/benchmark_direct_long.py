"""Screen direct U-Net on fragmented long FastestDet boxes, counting fallback time."""
from benchmark_long_routes import (ROOT,ARCHIVE,json,time,np,outer,pipeline,grid_runner,
                                   model,read_image,FairScanPaper,LongReceiptFallback)


def main(archive=False, inspect_case=None):
    original = outer.repair
    seg = model()
    paper = LongReceiptFallback(FairScanPaper())
    data = json.loads((ROOT/'reports/long_perf85.json').read_text())
    wa = sorted((ROOT/'data/input').glob('WhatsApp*.jpeg'))
    cases = [(p.name,p) for p in wa]*2 + [(r['id'],ARCHIVE/r['file']) for r in data
                                         if r['long'] or r['id']==43]
    if archive:
        cases = [(r["id"],ARCHIVE/r["file"]) for r in data]
    if inspect_case:
        cases = [(i,p) for i,p in cases if i in (55,10,43)]
    records = []
    with grid_runner() as (solve,det):
        det.table(np.zeros((640,480,3),np.uint8))
        for i,(idx,path) in enumerate(cases):
            pair = {}
            sizes = [0,-1] if archive else [0,320,384,448,480,512,576]
            for size in sizes[::1-2*((i+i//4)%2)]:
                log = dict(id=idx,size=size,attempt=False,accepted=False)
                def direct(im,e,fragmented):
                    if not fragmented or e[3]-e[1]<=1.75*(e[2]-e[0]):
                        return original(im,e,fragmented)
                    log['attempt'] = True
                    roi,edges = pipeline.area_for_table(im,dict(xyxy=e))
                    aspect = (e[3]-e[1])/(e[2]-e[0])
                    chosen = (384 if aspect<2 else 448 if aspect<2.4 else 576) if size==-1 else size
                    log['resolution'] = chosen
                    r = pipeline.fit_grid_roi(im,seg,roi,edges,resolution=chosen)
                    log['candidate_rows'] = r.get('row_count')
                    if r['state']=='candidate_supported' and r.get('columns')==4:
                        r['total_row'] = pipeline.total_row(im,r)
                        ys = np.array(r['cells']).reshape(-1,2)[:,1]
                        if (r['total_row']['state']=='boxed_candidate' and
                            max(abs(np.array([ys.min(),ys.max()])-e[[1,3]])) < .55*np.ptp(ys)/r['row_count']):
                            log['accepted'] = True
                            r.update(route='direct',receipt_length='unknown')
                            return r
                    return original(im,e,fragmented)
                outer.repair = direct if size else original
                try:
                    start = time.perf_counter()
                    r = solve(read_image(path),det,seg,missing_table_fallback=paper,direct_long=False,overlap_long=not size)
                    log.update(ms=round((time.perf_counter()-start)*1000,2),rows=r.get('row_count'))
                    assert not det.fastest_error,det.fastest_error
                    pair[size] = log,r
                finally:
                    outer.repair = original
            ref = pair[0][1]
            if inspect_case:
                inspect_case(idx,read_image(path),ref,pair[-1])
            for log,r in pair.values():
                a,b = np.array(ref['cells']),np.array(r['cells'])
                log['max_px'] = float(np.abs(a-b).max()) if a.shape==b.shape and a.size else None
                log['same_total'] = r['total_row']==ref['total_row']
                records.append(log)
                if log['attempt'] or (not log['size'] and idx in (10,43,55,59,63)):
                    print(idx,log['size'],log['ms'],log.get('candidate_rows'),log['rows'],log['accepted'],log['max_px'])
    if inspect_case:
        return
    (ROOT/'reports'/('direct_long_archive.json' if archive else 'direct_long.json')).write_text(json.dumps(records,indent=2))


if __name__=='__main__':
    import sys
    main("--archive" in sys.argv)
