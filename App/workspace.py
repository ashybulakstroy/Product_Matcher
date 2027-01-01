"""Receipt workspace: native Grid Maker rows with catalogue decisions alongside OCR."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
import logging
import re
import threading
import struct
from time import perf_counter

import cv2
import numpy as np
from rapidfuzz import process, fuzz
from .ocr.ocr_catalog_eval import ROOT, PASS_SIMILARITY, CatalogMatcher, load_catalog, normalize_name, review_reason
from .ocr.manual_mappings import ManualMappings
from .ocr.vat_marker_strict_v1 import vat_marker
from .ocr.receipt_editing import initialize_row, save_receipt, update_receipt
from .config import setting


def _prepare_search(entries):
    global _worker_catalog
    _worker_catalog = CatalogMatcher(entries, knowledge=False)


def _search_name(text):
    # Return the internal result including the 15 indices for this catalog snapshot.
    return _worker_catalog._automatic_match(text)


def confirm_compact_name(cell, match, matcher, crop):
    """Check uncertain spelling on a wider crop without changing product numbers."""
    from .ocr.real40 import second_view
    from .ocr.receipt_lexicon import signature, codes
    from .ocr.receipt_editing import _catalog_confirms_reading
    from .ocr.catalog_retry import confident
    best = match.get('best') or {}
    name = best.get('name')
    raw = cell.get('real40_raw')
    articles = {s['article'] for s in best.get('sources',[]) if s.get('article')}
    if (not raw or not name or len(articles)>1 or cell.get('real40_fallback')
            or match.get('source')=='manual_mapping' or best['score']<PASS_SIMILARITY
            or not match.get('gap') or signature(raw)!=signature(name)
            or codes(raw)!=codes(name) or _catalog_confirms_reading(cell,match,articles)):
        return match
    try:
        image = crop()
        if image is None:
            return match
        text, quality, risk = second_view(image,'wide')
        if risk or quality<.85 or signature(text)!=signature(name) or codes(text)!=codes(name):
            return match
        check = matcher.match(text)
        if (check.get('source')!='manual_mapping' and confident(check,90)
                and check['best']['name']==name):
            cell.update(real40_secondary=text, real40_review=False,
                        real40_confirmation='compact_wide', real40_status='По справочнику',
                        text_review_required=False, text_review_reasons=[])
    except Exception:
        logging.exception('Optional compact grid name verification failed')
    return match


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
        self.search_pool = None

    def ensure_catalog(self):
        directory = ROOT / "data/reference/torgsoft_ref"
        signature = tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(directory.glob("*.xlsx")) if not p.name.startswith("~$"))
        with self.catalog_lock:
            if signature != self.catalog_signature:
                entries, workbooks = load_catalog(directory)
                from .invoicing.hybrid_search import set_neighbors
                set_neighbors(entries)
                from .ocr.real40 import set_catalog
                set_catalog(entries)
                self.matcher, self.catalog_count = CatalogMatcher(entries, knowledge=self.knowledge), len(entries)
                self.catalog_index = {entry["normalized"]:entry for entry in entries}
                self.catalog_signature = signature
                if self.search_pool is not None:
                    self.search_pool.shutdown(wait=False, cancel_futures=True)
                    self.search_pool = None
                    self._start_search()

    def _start_search(self):
        # The worker receives the same catalog snapshot, never the OCR images
        # or manual mappings. Build it once, outside the upload path.
        try:
            self.search_pool = ProcessPoolExecutor(max_workers=1)
            self.search_pool.submit(_prepare_search, self.matcher.entries).result()
        except Exception:
            logging.exception('Catalog worker unavailable, using local search')
            if self.search_pool:
                self.search_pool.shutdown(wait=False, cancel_futures=True)
                self.search_pool = None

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
        direct = [entry for entry in self.matcher.entries if any(query.casefold() == source["article"].casefold() for source in entry["sources"])]
        ranked = [self.matcher.entries[index] for _, _, index in process.extract(normalize_name(query), self.matcher.names, scorer=fuzz.WRatio, limit=8)]
        found = {}
        for entry in direct + ranked:
            found.setdefault(entry["normalized"], dict(key=entry["normalized"], name=entry["name"],
                articles=sorted({source["article"] for source in entry["sources"] if source["article"]})))
        return list(found.values())[:8]

    def start(self):
        # Load the OCR pipeline before accepting the first upload.
        from .pipeline import process
        self.recognize = process
        from .grid.web_adapter import runtime
        from .ocr import warmup
        from .train.cache import ReceiptCache
        from .train.collector import Collector
        self.knowledge.initialize()
        runtime()
        warmup.start(is_ocr_busy=self.ocr_lock.locked)
        self.ensure_catalog()
        self._start_search()
        from .invoicing import analog_ranker
        analog_ranker.warmup()
        # Load the assignment solver and PDF fonts before the first upload.
        try:
            from scipy import optimize
            from .invoicing.invoice_pdf import register_fonts
            register_fonts()
        except Exception:
            logging.exception('Invoice warmup failed; retrying on demand')
        warmup.wait_full()
        self.collector = Collector(self.ocr_lock)
        self.cache = ReceiptCache(self.collector.memory)
        self.collector.thread.start()

    def stop(self):
        if self.search_pool:
            self.search_pool.shutdown(wait=True, cancel_futures=True)
        self.headers.shutdown(wait=True)
        if self.collector:
            self.collector.stop.set()
            self.collector.thread.join(3)

    @staticmethod
    def read_header(job, bounds, cached, image=None):
        if cached is not None:
            return cached,0
        if bounds is None or setting('READ_HEADER','1')!='1':
            return '',0
        t=perf_counter()
        from .header import header_text
        if image is None:
            image=cv2.imread(str(job.directory/'original.png'))
        header=header_text(image,bounds)

        return header,round((perf_counter()-t)*1000,2)

    def process(self, job):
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
                    if phase == 'Подготовка OCR и чтение ячеек':
                        job.phase('ocr', 35, 'Распознавание и проверка чека')
                    job.publish('message',title=phase)
            def capture_grid(*source):
                job.table_source = source
            progress.capture_grid = capture_grid
            progress.file_images = True
            header_future = None
            def start_header(image, bounds):
                nonlocal header_future
                header_future = self.headers.submit(self.read_header, job, bounds, None, image)
            progress.start_header = start_header
            progress.name_crops = {}
            # OCR publishes names under the live receipt lock. Queue immutable
            # strings only; diameter correction and row classification come later.
            with self.catalog_lock:
                initial_matcher, search = self.matcher, self.search_pool
            pending = {}
            def on_name(text):
                if search and text.strip() and text not in pending and not vat_marker(text):
                    try:
                        pending[text] = search.submit(_search_name, text)
                    except RuntimeError:
                        logging.exception('Catalog worker stopped, using local search')
            progress.on_name = on_name
            try:
                receipt = self.cache.run(self.recognize, (job.directory/'upload.bin').read_bytes(),
                                         progress, job.id, fresh=getattr(job, 'fresh', False))
                job.check_cancelled()
            except Exception:
                for future in pending.values():
                    future.cancel()
                raise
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
            captured = getattr(progress,'receipt_mesh',None)
            if captured is not None or mesh.exists():
                if captured is not None:
                    grid,amount = captured
                else:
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
            if header_future is None:
                header_future=self.headers.submit(self.read_header,job,bounds,receipt.get('header_text'))
            for asset in job.artifacts:
                job.publish('artifact',artifact=asset)
            for row in rows:
                row['stage']='ocr'
            ready = {text for text, future in pending.items()
                     if future.done() and not future.cancelled() and future.exception() is None}
            job.publish('draft_rows',rows=rows,pass_similarity=PASS_SIMILARITY)
            job.phase('matching',80,'Сопоставление со справочником')
            self.ensure_catalog()
            matcher = self.matcher
            products = {r['cells']['name']['text'] for r in rows if r['kind']=='product'}
            for text in list(pending):
                if matcher is not initial_matcher or text not in products:
                    pending.pop(text).cancel()
            receipt['catalog_ready_at_draft'] = len(ready.intersection(pending))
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
                if cell['text'] in pending and r['kind']=='product':
                    try:
                        # Only reuse the automatic result. match() still applies
                        # the current manual mappings before any OCR retry.
                        matcher.cache[normalize_name(cell['text'])] = pending.pop(cell['text']).result()
                    except Exception:
                        logging.exception('Early catalog search failed, retrying locally')
                match=matcher.match(cell['text']) if r['kind']=='product' else dict(
                    status='excluded_'+r['kind'],best=None,top_matches=[])
                if r['kind']=='product' and not r.get('name_confirmed') and not receipt.get('cache',{}).get('manual'):
                    # Real40 already manages its own reserve and alternate
                    # readings. Avoid launching another OCR pipeline here.
                    real40_done = (cell.get('real40_raw') is not None
                                   and setting('OCR_REAL40_FAST_CATALOG','1')=='1')
                    if real40_done and not cell.get('real40_review'):
                        from .ocr.catalog_retry import confident
                        if not confident(match,PASS_SIMILARITY):
                            cell.update(real40_review=True,text_review_required=True,
                                        text_review_reasons=['real40_catalog_unconfirmed'])
                    if (real40_done and cell.get('real40_review') and
                            receipt.get('geometry',{}).get('routing',{}).get('fastest_decision')=='compact_geometry'):
                        match = confirm_compact_name(cell,match,matcher,lambda: name_crop(r))
                    if not real40_done and not cell.get('real40_review'):
                        match=retry_name(cell,match,matcher,PASS_SIMILARITY,lambda: name_crop(r))
                best=match['best'] or {}
                r.update(match=match,similarity=best.get('score'),stage='matched',
                         ocr_name_confidence_pct=round((cell.get('confidence') or 0)*100,2),
                         articles=sorted({s['article'] for s in best.get('sources',[]) if s.get('article')}))
                r['review_reason']=review_reason(r)
                initialize_row(r,PASS_SIMILARITY)
            receipt['matching_ms']=round((perf_counter()-t)*1000,2)
            warnings=list(receipt.get("geometry",{}).get("warnings",[]))
            waiting = not header_future.done()
            if waiting:
                job.phase('header_wait', 90, 'Ожидание распознавания шапки чека')
            wait_start = perf_counter()
            try:
                header,receipt['header_ms']=header_future.result()
            except Exception as error:
                header=''
                warnings.append(f'Не удалось прочитать шапку чека ({type(error).__name__})')
            receipt['header_wait_ms'] = round((perf_counter()-wait_start)*1000,2) if waiting else 0
            job.phase('assemble', 95, 'Сборка и сохранение чека')
            receipt['header_text']=header
            from .header import parse_date, parse_order
            date=parse_date(header)
            order=parse_order(header)
            raw='\n'.join([header]+[' '.join(str(c['text']) for c in r['cells'].values()) for r in rows])
            (job.directory/'ocr_rectified.txt').write_text(raw,encoding='utf8')
            receipt.update(revision=0,finalized=False,audit_log=[],filename=job.filename, order_number=order,
                           date=date, raw_text=raw, warnings=warnings,
                           pass_similarity=PASS_SIMILARITY,catalog_names=self.catalog_count,
                           downloads={k:f'/api/jobs/{job.id}/files/{v}' for k,v in
                                      [('json','receipt.json'),('csv','receipt.csv'),('text','ocr_rectified.txt')]})
            update_receipt(receipt)
            job.check_cancelled()
            receipt['elapsed_ms']=round((perf_counter()-started)*1000)
            save_receipt(job.directory,receipt)
            return receipt
