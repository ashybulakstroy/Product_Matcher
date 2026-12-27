"""Receipt workspace: native Grid Maker rows with catalogue decisions alongside OCR."""
from concurrent.futures import ThreadPoolExecutor
import re
import threading
import struct
from time import perf_counter

import cv2
import numpy as np
from rapidfuzz import process, fuzz
from .ocr.ocr_catalog_eval import ROOT, PASS_SIMILARITY, CatalogMatcher, load_catalog, review_reason
from .ocr.manual_mappings import ManualMappings
from .ocr.receipt_editing import initialize_row, save_receipt, update_receipt
from .config import setting


class ReceiptPipeline:
    def __init__(self, knowledge=None, *, split_product_rows=True):
        self.collector = None
        self.split_product_rows = split_product_rows
        self.knowledge = knowledge if knowledge is not None else ManualMappings()
        self.headers = ThreadPoolExecutor(max_workers=1, thread_name_prefix="header")
        self.matcher = None
        self.catalog_signature = None
        self.catalog_count = 0
        self.ocr_lock = threading.Lock()
        self.catalog_lock = threading.RLock()
        self.catalog_index = {}

    def ensure_catalog(self):
        directory = ROOT / "data/reference/torgsoft_ref"
        signature = tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(directory.glob("*.xlsx")) if not p.name.startswith("~$"))
        with self.catalog_lock:
            if signature != self.catalog_signature:
                entries, workbooks = load_catalog(directory)
                self.matcher, self.catalog_count = CatalogMatcher(entries, knowledge=self.knowledge), len(entries)
                self.catalog_index = {entry["normalized"]:entry for entry in entries}
                self.catalog_signature = signature

    def catalog_entry(self, key):
        self.ensure_catalog()
        return self.catalog_index.get(key)

    def remember_selection(self, before, after, payload, job_id):
        if not payload.get("catalog_key") or not payload.get("confirm_name"):
            return None
        previous = next((row for row in before["rows"] if row["row_id"] == payload.get("row")), None)
        if not previous or previous["kind"] != "product":
            return None
        if not (payload.get("learn_mapping") or previous.get("needs_name_review") or
                previous.get("catalog_key") != payload["catalog_key"]):
            return None
        selected = next(row for row in after["rows"] if row["row_id"] == previous["row_id"])
        entry = self.catalog_entry(selected["catalog_key"])
        return self.knowledge.remember(previous["cells"]["name"]["text"], entry, selected["article"], job_id, previous["row_id"])

    def search_catalog(self, query):
        self.ensure_catalog()
        query = str(query).strip()[:200]
        if len(query) < 2:
            return []
        from App.ocr.ocr_catalog_eval import normalize_name
        direct = [entry for entry in self.matcher.entries if any(query.casefold() == source["article"].casefold() for source in entry["sources"])]
        ranked = [self.matcher.entries[index] for _, _, index in process.extract(normalize_name(query), self.matcher.names, scorer=fuzz.WRatio, limit=8)]
        found = {}
        for entry in direct + ranked:
            found.setdefault(entry["normalized"], dict(key=entry["normalized"], name=entry["name"],
                articles=sorted({source["article"] for source in entry["sources"] if source["article"]})))
        return list(found.values())[:8]

    def start(self):
        from .grid.web_adapter import runtime
        from .ocr import warmup
        from .train.cache import ReceiptCache
        from .train.collector import Collector
        self.knowledge.initialize()
        runtime()
        warmup.start(is_ocr_busy=self.ocr_lock.locked)
        self.ensure_catalog()
        warmup.wait_full()
        self.collector = Collector(self.ocr_lock)
        self.cache = ReceiptCache(self.collector.memory)
        self.collector.thread.start()

    def stop(self):
        self.headers.shutdown(wait=True)
        if self.collector:
            self.collector.stop.set()
            self.collector.thread.join(3)

    @staticmethod
    def read_header(job, bounds, cached):
        if cached is not None:
            return cached,0
        if bounds is None or setting('READ_HEADER','1')!='1':
            return '',0
        t=perf_counter()
        from .header import header_text
        image=cv2.imread(str(job.directory/'original.png'))
        header=header_text(image,bounds)

        return header,round((perf_counter()-t)*1000,2)

    def process(self, job):
        from .pipeline import process as recognize
        if self.collector is None:
            self.start()
        with self.ocr_lock:
            started = perf_counter()
            job.phase("geometry", 8, "Поиск таблицы и построение сетки")
            def progress(update):
                job.check_cancelled()
                job.preview = update
                phase=update.get('phase')
                if phase and phase!=getattr(job,'last_ocr_phase',None):
                    job.last_ocr_phase=phase
                    job.publish('message',title=phase)
            def capture_grid(*source):
                job.table_source = source
            progress.capture_grid = capture_grid
            progress.name_crops = {}
            receipt = self.cache.run(recognize, (job.directory/'upload.bin').read_bytes(),
                                     progress, job.id, fresh=getattr(job, 'fresh', False))
            job.check_cancelled()
            receipt.pop('rectified', None)
            for key, title in [('original','Исходный чек')]:
                receipt.pop(key, None)
                file = job.directory / (key+'.png')
                if not file.exists():
                    continue
                with file.open('rb') as f:
                    w,h = struct.unpack('>II',f.read(24)[16:])
                asset = dict(key=key, filename=file.name, url=f'/api/jobs/{job.id}/files/{file.name}',
                             width=w,height=h,title=title,subtitle='Grid Maker',role=key)
                job.artifacts.append(asset)
            rows = receipt['rows']
            if not rows:
                raise ValueError('Товарные строки не найдены. Проверьте, что таблица видна на фото.')
            mesh = job.directory/'grid_mesh.npz'
            bounds=None
            if mesh.exists():
                with np.load(mesh) as z:
                    grid=z['cells']
                    amount=z['amount']
                bounds=grid[0]
                for asset in job.artifacts:
                    if asset['key']=='original':
                        if len(amount) and receipt['geometry'].get('total_state')=='boxed_candidate':
                            asset['totalBox']=amount.tolist()
                        asset['cells']=[dict(row=r['row_id'],role=k,kind=r['kind'],box=grid[r['row_id'],i].tolist())
                            for r in rows if r['row_id']<len(grid)
                            for k,i in receipt['geometry']['columns'].items() if i<grid.shape[1]]
            header_future=self.headers.submit(self.read_header,job,bounds,receipt.get('header_text'))
            for asset in job.artifacts:
                job.publish('artifact',artifact=asset)
            for row in rows:
                row['stage']='ocr'
            job.publish('draft_rows',rows=rows,pass_similarity=PASS_SIMILARITY)
            job.phase('matching',80,'Сопоставление со справочником')
            self.ensure_catalog()
            t=perf_counter()
            from .ocr.catalog_retry import retry_name
            rectified = None
            def name_crop(row):
                nonlocal rectified
                image = progress.name_crops.get(row['row_id'])
                if image is not None:
                    return image
                if rectified is None:
                    rectified = cv2.imread(str(job.directory/'rectified.png'))
                x,y,u,v = row['cells']['name']['bbox']
                return rectified[y:v,x:u] if rectified is not None else None
            for r in rows:
                job.check_cancelled()
                for key in ('matching_applied','catalog_key','article','name_origin','name','name_confirmed','match_review_reason','needs_name_review'):
                    r.pop(key,None)
                cell=r['cells']['name']
                match=self.matcher.match(cell['text']) if r['kind']=='product' else dict(
                    status='excluded_'+r['kind'],best=None,top_matches=[])
                if r['kind']=='product' and not r.get('name_confirmed') and not receipt.get('cache',{}).get('manual'):
                    match=retry_name(cell,match,self.matcher,PASS_SIMILARITY,lambda: name_crop(r))
                best=match['best'] or {}
                r.update(match=match,similarity=best.get('score'),stage='matched',
                         ocr_name_confidence_pct=round((cell.get('confidence') or 0)*100,2),
                         articles=sorted({s['article'] for s in best.get('sources',[]) if s.get('article')}))
                r['review_reason']=review_reason(r)
                initialize_row(r,PASS_SIMILARITY)
            receipt['matching_ms']=round((perf_counter()-t)*1000,2)
            warnings=list(receipt.get("geometry",{}).get("warnings",[]))
            try:
                header,receipt['header_ms']=header_future.result()
            except Exception as error:
                header=''
                warnings.append(f'Не удалось прочитать шапку чека ({type(error).__name__})')
            receipt['header_text']=header
            date=re.search(r"\b\d{2}[./]\d{2}[./]20\d{2}\b",header)
            order=re.search(r"(?:тапсырыс|заказ|№|\bno\b|\bne\b)[^\d\n]{0,15}(\d{6,})",header,re.I)
            raw='\n'.join([header]+[' '.join(str(c['text']) for c in r['cells'].values()) for r in rows])
            (job.directory/'ocr_rectified.txt').write_text(raw,encoding='utf8')
            receipt.update(revision=0,finalized=False,audit_log=[],filename=job.filename, order_number=order[1] if order else '',
                           date=date[0] if date else '', raw_text=raw, warnings=warnings,
                           pass_similarity=PASS_SIMILARITY,catalog_names=self.catalog_count,
                           downloads={k:f'/api/jobs/{job.id}/files/{v}' for k,v in
                                      [('json','receipt.json'),('csv','receipt.csv'),('text','ocr_rectified.txt')]})
            update_receipt(receipt)
            job.check_cancelled()
            receipt['elapsed_ms']=round((perf_counter()-started)*1000)
            save_receipt(job.directory,receipt)
            return receipt
