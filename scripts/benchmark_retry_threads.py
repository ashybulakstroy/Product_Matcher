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
    base.infer=infer
    nets={'4':base,'4_dynamic':model(threads=4,dynamic_block=4),'8':model(threads=8),'8_dynamic':other}
    for net in nets.values():
        net.inp_height=net.inp_width=768
        net.infer(samples[0][1])
    out=[]
    for k,(idx,x) in enumerate(samples):
        row=dict(id=idx)
        masks=[]
        keys=list(nets)
        offset=k%4
        for key in keys[offset:]+keys[:offset]:
            t=time.perf_counter()
            masks.append(nets[key].infer(x))
            row[key]=1000*(time.perf_counter()-t)
        row['same']=all(np.array_equal(masks[0],m) for m in masks)
        out.append(row)
    (ROOT/'reports/retry_threads.json').write_text(json.dumps(out,indent=2))
    print(len(out),all(r['same'] for r in out))
    for key in nets:
        v=[r[key] for r in out]
        print(key,round(np.median(v),1),round(sum(v),1),np.round(v))
if __name__=='__main__':run()
