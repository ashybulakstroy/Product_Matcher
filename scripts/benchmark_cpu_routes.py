"""CPU experiments for Grid Maker. Run from the repository root in the project venv.

Extra packages: openvino==2026.5.1 onnx==1.23.2 ml_dtypes==0.7.0 protobuf==7.37.0
Install them into TEMP/ov38libs. Generated models and raw timings stay in TEMP.
Run this script with each of the following argument lists, then report_cpu_routes.py:

    prepare
    pilot 3 ovpure ov int8 slim geo logits hybrid pico8 ovgeo ort8
    geom 3 geo fastgeo lut
    full 1 fastgeo hybrid lut
    confirm 5 tuned fastgeo
    fullconfirm 3 tuned

Single-process benchmark only. The geometry experiment swaps module functions temporarily.
"""
import os
import sys
import time
import json
import random
from pathlib import Path

TEMP = Path(os.environ["TEMP"])
sys.path.insert(0, str(TEMP / "ov38libs"))
import cv2
import numpy as np
import onnxruntime as ort
from batch_receipt_grid import (ROOT, unique_cases, read_image, model, ReceiptValidator,
                                LongReceiptFallback, FairScanPaper, solve)
import receipt_grid_pipeline as gp
import printed_rule_grid as grid
from fast_receipt_grid import solve_routed, FastDetector
from receipt_roi_validator import MEAN, STD

cv2.setNumThreads(4)
MODELS = ROOT / 'models'
PICO = MODELS/'picodet_layout_1x_table.onnx'
UNET = MODELS/'unet.onnx'
CAL = 12
OLD = Path('C:/Work/Prj_36_OCR2/data/output')
NEW = sorted((ROOT/'data/input').glob('WhatsApp*.jpeg'))
MASK = gp.line_mask
LUT = (np.arange(256,dtype=np.float32)[:,None,None]/255-MEAN)/STD

def photos():
    result = []
    for case in unique_cases(OLD):
        im = read_image(case['photo'])
        if im is not None and im.min() != 255:
            result.append(case['photo'])
    return result

def prepare():
    from onnxruntime.quantization import quantize_static, QuantType, CalibrationDataReader
    class Feed(CalibrationDataReader):
        def __init__(self, samples):
            self.samples = iter(samples)
        def get_next(self):
            return next(self.samples,None)
    det = ReceiptValidator(allow_spinning=False)
    seg = model()
    inputs, crops = [], []
    for f in photos()[:CAL]:
        im = read_image(f)
        h,w = im.shape[:2]
        a = cv2.LUT(cv2.cvtColor(cv2.resize(im,(608,800),interpolation=cv2.INTER_CUBIC),cv2.COLOR_BGR2RGB),LUT)
        inputs.append(dict(image=np.ascontiguousarray(a.transpose(2,0,1)[None]),scale_factor=np.array([[800/h,608/w]],np.float32)))
        tables = det.table(im)
        if tables:
            l,t,r,b = gp.area_for_table(im,tables[0])[0]
            im = im[t:b,l:r]
        seg.inp_height = seg.inp_width = 512
        crops.append(dict(input=np.ascontiguousarray(seg.preprocess(im)['img'])))
    for path, samples, name in [(UNET,crops,'u8'),(PICO,inputs,'d8')]:
        out = TEMP/f'bench38_{name}.onnx'
        quantize_static(str(path),str(out),Feed(samples),op_types_to_quantize=['Conv'],
                        per_channel=False,weight_type=QuantType.QInt8,activation_type=QuantType.QInt8)
        print(name,out.stat().st_size,flush=True)

def slim():
    import onnx
    # Drop softmax before argmax, optionally bypass four residual blocks of this exact model.
    for label,skip in [('logits',[]),('slim',[64,82,142,169])]:
        m = onnx.load(UNET)
        nodes = list(m.graph.node)
        assert nodes[277].op_type=='ArgMax' and nodes[272].op_type=='ReduceMax'
        nodes[277].input[0] = nodes[272].input[0]
        for idx in skip:
            assert nodes[idx].op_type=='Add' and nodes[idx+1].op_type=='Relu'
            nodes[idx+1].input[0] = nodes[idx].input[1]
        used = {x.name for x in m.graph.output}
        kept = []
        for n in reversed(nodes):
            if used.intersection(n.output):
                kept.append(n)
                used.update(n.input)
        del m.graph.node[:]
        m.graph.node.extend(reversed(kept))
        for v in list(m.graph.initializer):
            if v.name not in used:
                m.graph.initializer.remove(v)
        onnx.checker.check_model(m)
        onnx.save(m,TEMP/f'bench38_{label}.onnx')

if __name__=='__main__' and 'prepare' in sys.argv:
    slim()
    prepare()
    sys.exit()

class OVSession:
    def __init__(self,core,path,threads=4):
        self.compiled = core.compile_model(core.read_model(str(path)),'CPU',
            {'INFERENCE_NUM_THREADS':threads,'NUM_STREAMS':'1','PERFORMANCE_HINT':'LATENCY'})
    def get_inputs(self):
        from types import SimpleNamespace
        return [SimpleNamespace(name=i.get_any_name()) for i in self.compiled.inputs]
    def run(self,_,inputs):
        return list(self.compiled(inputs,share_inputs=True).values())

class Detector:
    def __init__(self,session):
        self.session = session
    def table(self,im):
        h,w = im.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(im,(608,800),interpolation=cv2.INTER_CUBIC),cv2.COLOR_BGR2RGB)
        a = cv2.LUT(rgb,LUT)
        pred,count = self.session.run(None,dict(image=np.ascontiguousarray(a.transpose(2,0,1)[None]),
                                               scale_factor=np.array([[800/h,608/w]],np.float32)))
        return [{'score':float(v[1]),'xyxy':v[2:6].tolist()} for v in pred[:int(count[0])] if int(v[0])==0 and v[1]>=.5]

def initial_geometry(m,im,size,**kw):
    gray = cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    h,w = gray.shape
    gray = cv2.resize(gray,(600,max(8,round(600*h/w))),interpolation=cv2.INTER_AREA)
    ink = cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,19,8)
    result = np.zeros_like(gray)
    for axis in (0,1):
        a = ink if not axis else ink.T.copy()
        length = max(20,round(a.shape[1]*.055))
        a = cv2.dilate(a,np.ones((3,1),np.uint8))
        a = cv2.morphologyEx(a,cv2.MORPH_OPEN,np.ones((1,length),np.uint8))
        a = cv2.morphologyEx(a,cv2.MORPH_CLOSE,np.ones((1,11),np.uint8))
        result[(a if not axis else a.T)>0] = 1+axis
    return result,1

def geometry(m,im,size,close=5,cut=6,span=55,**kw):
    gray=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY)
    h,w=gray.shape
    gray=cv2.resize(gray,(600,max(8,round(600*h/w))),interpolation=cv2.INTER_LINEAR)
    ink=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_MEAN_C,cv2.THRESH_BINARY_INV,15,cut)
    ink[:,:12]=0;ink[:,-12:]=0
    result=np.zeros_like(gray)
    for axis in (0,1):
        a = ink if not axis else ink.T.copy()
        a = cv2.dilate(a,np.ones((3,1),np.uint8))
        a = cv2.morphologyEx(a,cv2.MORPH_CLOSE,np.ones((1,close),np.uint8))
        a = cv2.morphologyEx(a,cv2.MORPH_OPEN,np.ones((1,span),np.uint8))
        result[(a if not axis else a.T)>0]=1+axis
    return result,1

def upright_trace(im,mask,edges):
    # Only test the upright profile. The standard fallback handles rotations.
    h = grid.mask_rules(mask==1,0)
    v = grid.mask_rules(mask==2,1)
    fit = grid.select_rules(h,v,mask.shape,set(edges))
    if fit:
        return 0,mask.shape,fit

def attempt(im,det,seg,variant):
    tuned = variant == 'tuned'
    tables = det.table(im)
    if len(tables)!=1:
        return
    roi,edges = gp.area_for_table(im,tables[0])
    l,t,r,b = roi
    if edges or not .25 < (b-t)/(r-l) < (2.6 if tuned else 2):
        return
    old_trace = gp.trace
    gp.line_mask = initial_geometry if variant=='initial' else geometry
    if tuned:
        gp.trace = upright_trace
        gp.line_mask = lambda m,i,z,**kw: geometry(m,i,z,3,5,42)
    try:
        out = gp.fit_grid_roi(im,seg,roi,[])
    finally:
        gp.line_mask = MASK
        gp.trace = old_trace
    if out['state']=='candidate_supported' and out['columns']==4:
        out['timings_ms']['geometry'] = out['timings_ms'].pop('unet')
        out['total_row'] = gp.total_row(im,out)
        if out['total_row']['state']=='boxed_candidate':
            out['route']='geometry'
            return out

class CachedTable:
    def __init__(self,d,im):
        self.d,self.im,self.tables = d,im,d.table(im)
    def table(self,im):
        return self.tables if im is self.im else self.d.table(im)

def run(f,det,seg,paper,geo):
    start = time.perf_counter()
    im = read_image(f)
    if geo:
        det = CachedTable(det,im)
    if isinstance(det,FastDetector):
        out = solve_routed(im,det,seg,begin=start,missing_table_fallback=paper)
    else:
        out = attempt(im,det,seg,geo) if geo else None
    if out is None:
        out = solve(im,det,seg,begin=start,missing_table_fallback=paper)
    ms = gp.elapsed(start)
    return dict(ms=ms,state=out['state'],route=out['route'],cells=out['cells'],
                rows=out.get('row_count'),cols=out.get('columns'),total=out['total_row'],time=out['timings_ms'],
                routing=out.get('routing'))

def check(a,b):
    if any(a.get(k)!=b.get(k) for k in ('state','rows','cols')) or a['total']['state']!=b['total']['state']:
        return -1
    if not a['cells']:
        return 0
    return float(np.linalg.norm(np.asarray(a['cells'])-np.asarray(b['cells']),axis=-1).max())

def bench(files,n,keys,name):
    paper = LongReceiptFallback(FairScanPaper())
    seg = model()
    det = ReceiptValidator(allow_spinning=False)
    core = None
    sessions = {'u':seg.session.session,'d':det.session}
    routes = {}
    for key in keys:
        d,u = {'base':('d','u'),'ov':('od','ou'),'int8':('od8','ou8'),
               'slim':('od','oslim'),'geo':('d','u'),'logits':('od','ologits'),
               'hybrid':('od','ou8'),'pico8':('od8','ologits'),'ovgeo':('od','ologits'),'fastgeo':('d','u'),
               'ort8':('qd8','qu8'),'ovpure':('od','ou'),'lut':('d','u'),'tuned':('d','u'),
               'screen':('d','u')}[key]
        for tag in (d,u):
            if tag in sessions:
                continue
            path = {'d':PICO,'u':UNET}.get(tag[1:],TEMP/f'bench38_{tag[1:]}.onnx')
            if tag.startswith('q'):
                opts = ort.SessionOptions()
                opts.intra_op_num_threads=4
                opts.add_session_config_entry('session.intra_op.allow_spinning','0')
                sessions[tag]=ort.InferenceSession(str(path),opts,providers=['CPUExecutionProvider'])
            else:
                if core is None:
                    import openvino as ov
                    core = ov.Core()
                sessions[tag]=OVSession(core,path)
        detector = Detector(sessions[d])
        if key=='screen':
            detector = object.__new__(FastDetector)
            detector.session = sessions[d]
        if key in ('base','geo','ovpure'):
            detector = object.__new__(ReceiptValidator)
            detector.session = sessions[d]
        geo = key if key in ('geo','ovgeo','fastgeo','tuned') else None
        routes[key] = (detector,sessions[u],'initial' if geo and name=='cpu38_pilot' else geo)
    def execute(k,f):
        detector,seg.session.session,geo = routes[k]
        return run(f,detector,seg,paper,geo)
    for k in keys:
        execute(k,NEW[-1])
    results = {k:[] for k in keys}
    rng = random.Random(38)
    for trial in range(n):
        for f in files:
            order = list(keys)
            rng.shuffle(order)
            for k in order:
                results[k].append(execute(k,f))
        print('pass',trial+1,flush=True)
    (TEMP/f'{name}.json').write_text(json.dumps(dict(files=list(map(str,files)),data=results)),encoding='utf8')
    for k,runs in results.items():
        med = np.median(np.array([r['ms'] for r in runs]).reshape(n,-1),axis=0)
        errors = [check(a,b) for a,b in zip(results['base'],runs)]
        print(k,np.round(np.percentile(med,[50,95]),1),np.round(med) if len(files)<10 else '',
              'changes',errors.count(-1),'max_px',round(max(errors),2),'geo',sum(r['route']=='geometry' for r in runs),flush=True)

if __name__=='__main__':
    full = sys.argv[1].startswith('full')
    bench(photos() if full else NEW,int(sys.argv[2]),['base']+sys.argv[3:],'cpu38_'+sys.argv[1])
