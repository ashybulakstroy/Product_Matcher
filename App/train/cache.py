"""Exact-input web cache. Job artifacts are independent, including later edits."""
import base64
import logging
import os
import time
from hashlib import sha256
from uuid import uuid4

from App.config import ROOT, display_path, setting
from .memory import active, load, write

META = 'recognition_key.json'


def version():
    digest = sha256()
    for root,pattern in ((ROOT/'App','*.py'),(ROOT/'models','*.onnx'),(ROOT/'App','*.npz')):
        for p in sorted(root.rglob(pattern)):
            stat = p.stat()
            digest.update(str((p,stat.st_size,stat.st_mtime_ns)).encode())
    digest.update(str(sorted((k,v) for k,v in os.environ.items() if k.startswith('OCR_'))).encode())
    return digest.hexdigest()


class ReceiptCache:
    def __init__(self, memory):
        self.memory = memory
        self.folder = memory.folder
        self.version = version()
        self.index = {}
        self.hits = 0
        self.edits = {}
        for path in self.folder.glob('*/'+META):
            try:
                meta = load(path)
                job = path.parent
                if (job/'receipt_edited.json').exists():
                    self.invalidate(job)
                elif meta.get('valid') and not meta.get('hit'):
                    self.index[meta['key']] = job
            except (OSError,ValueError,KeyError):
                logging.exception('Cache entry skipped: %s',path)

    def invalidate(self,job):
        path = job/META
        if path.exists():
            source = load(path)['source']
            revision = (job/'receipt_edited.json').stat().st_mtime_ns
            if source not in self.edits or revision >= self.edits[source][0]:
                self.edits[source] = (revision,job)

    def run(self, process, data, publish=None, job_id=None, *, rectify=False, fresh=False):
        start, cpu = time.perf_counter(),time.process_time()
        job_id = job_id or uuid4().hex
        source = sha256(data).hexdigest()
        config = ROOT/'.env'
        revision = config.stat().st_mtime_ns if config.exists() else 0
        aliases = sorted(self.memory.aliases.items())
        from App.ocr.real40 import BASE
        pointer=BASE/'active.txt'
        generation=pointer.read_bytes() if pointer.exists() else b''
        base = sha256(repr((source,rectify,self.version,revision,generation)).encode()).hexdigest()
        key = sha256(repr((base,aliases)).encode()).hexdigest()
        enabled = setting('OCR_RECEIPT_CACHE','1')=='1'
        old = self.index.get(key)
        job = self.folder/job_id
        manual = source in self.edits
        if manual:
            old = self.edits[source][1]
        if enabled and not fresh and old:
            try:
                if not manual or load(old/META).get('base')==base:
                    hit = self.replay(old,job,base,key,source,start,cpu,manual)
                    if hit:
                        return hit
            except Exception:
                if (job/'input.bin').exists():
                    raise
                logging.exception('Unusable receipt cache, running full OCR')
                self.index.pop(key,None)
        token = active.set(self.memory)
        try:
            result = process(data,publish,job_id,rectify=rectify)
        finally:
            active.reset(token)
        if enabled:
            try:
                valid = result.get('math_match') and result.get('ocr_validation_status')=='consistent'
                write(job/META,dict(source=source,base=base,key=key,hit=False,valid=valid))
                if valid:
                    self.index[key] = job
            except OSError:
                logging.exception('Could not index receipt')
        return result

    def replay(self,old,job,base,key,source,start,cpu,manual):
        if sha256((old/'input.bin').read_bytes()).hexdigest()!=source:
            raise ValueError('Source hash mismatch')
        receipt = load(old/('receipt_edited.json' if manual else 'receipt.json'))
        if receipt['job_id']!=old.name or not receipt['math_match'] or receipt['ocr_validation_status']!='consistent':
            return
        files = ['input.bin','original.png','rectified.png','grid_mesh.npz','rectification_map.npz',
                 'numeric_experiment.json','grid_ordinals.json','detector_routing.json']
        artifacts = {name:(old/name).read_bytes() for name in files
                     if name not in ('grid_ordinals.json','detector_routing.json') or (old/name).exists()}
        images = {name[:-4]:'data:image/png;base64,'+base64.b64encode(content).decode()
                  for name,content in artifacts.items() if name.endswith('.png')}
        directory = display_path(job)
        receipt.update(job_id=job.name,job_directory=directory,cache=dict(hit=True,source_job=old.name,manual=manual),
                       performance_file=directory+'/performance_profile.json',
                       processing_log_file=directory+'/processing_log.json',
                       numeric_experiment_file=directory+'/numeric_experiment.json',
                       processing_log=[],problem_text=None,problem_digits=None)
        for name in ('e4_early_comparison','problem_performance'):
            receipt.pop(name,None)
        receipt['geometry']['inverse_map']=directory+'/rectification_map.npz'
        receipt['geometry']['cached_from']=old.name
        receipt['e4_adaptive']={'enabled':False}
        receipt['rec_trace']={'rec_only_model_invocations':0,'detector_pipeline_invocations':0}
        job.mkdir(exist_ok=(job/'upload.bin').is_file() and not (job/'input.bin').exists())
        for name,content in artifacts.items():
            (job/name).write_bytes(content)
        write(job/META,dict(source=source,base=base,key=key,hit=True))
        write(job/'processing_log.json',[])
        ms = round((time.perf_counter()-start)*1000,3)
        used = round((time.process_time()-cpu)*1000,3)
        sample = dict(name='Кеш · повторная загрузка того же фото', wall_ms=ms,process_cpu_ms=used)
        receipt['performance'] = dict(samples=[sample],wall_ms=ms,process_cpu_ms=used,
            cpu_core_equivalents=used/max(ms,.001),peak_process_cpu_percent=0,peak_system_cpu_percent=0,cpu_history=[])
        receipt['timings']=dict(geometry_s=0,ocr_s=0,total_s=round(ms/1000,3))
        write(job/'performance_profile.json',receipt['performance'])
        write(job/'receipt.json',receipt)
        self.hits+=1
        return dict(receipt,**images)
