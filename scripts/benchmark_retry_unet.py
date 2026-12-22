"""Isolate U-Net on the actual 768px retry crops, including expanded regions."""
from benchmark_margin import ROOT,old,read_image,np,model,solve_routed,cpu,time,json

def run():
    base=model()
    other=model(threads=8,dynamic_block=4)
    samples=[]
    infer=base.infer
    def record(x):
        if base.inp_width==768:samples.append((idx,x))
        return infer(x)
    base.infer=record
    for idx in (25,64,80,21,81):
        solve_routed(read_image(ROOT/old[idx-1]['file']),cpu,base)
    other.inp_height=other.inp_width=768
    other.infer(samples[0][1])
    out=[]
    for k,(idx,x) in enumerate(samples):
        row=dict(id=idx)
        masks=[]
        for key,fn in ([('base',infer),('parallel',other.infer)][::1 if k%2 else -1]):
            t=time.perf_counter()
            masks.append(fn(x))
            row[key]=1000*(time.perf_counter()-t)
        row['same']=np.array_equal(*masks)
        out.append(row)
    (ROOT/'reports/retry_unet.json').write_text(json.dumps(out,indent=2))
    print(len(out),all(r['same'] for r in out))
    for key in ['base','parallel']:
        print(key,np.percentile([r[key] for r in out],[50,95]),sum(r[key] for r in out))
if __name__=='__main__':run()
