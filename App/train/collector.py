"""Local pseudo-labels. No model updates or network access in the web process."""
from collections import Counter
from hashlib import sha256
import json
import logging
from queue import Queue, Empty
from threading import Event, Thread
from time import perf_counter, thread_time

import cv2
import numpy as np

from App.config import ROOT, output_directory
from .memory import Memory, FILE

VERDICT = 'grid_training.json'
ACCEPT = ('SILVER', 'HARD')


OCR_REASONS = {'correction','math_or_review','printed_total','ordinals','missing_name',
               'printed_line_total','unexpected_row','row_math','sum','total','edited'}


def rejection(d):
    # The pipeline and the edit endpoint both recompute math_match on the server.
    if d.get('math_match') is not True:
        return 'math_failed'
    g = d['geometry']
    if g['state'] != 'candidate_supported':
        return 'partial_grid'
    rows, cols = g['line_support']
    if (rows or 0) < .40 or (cols or 0) < .40:
        return 'weak_lines'


def printed_rules(cells, image):
    """Sample between vertices, checking for a dark stroke within two pixels."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    horizontal = np.concatenate((cells[:,:,:9], cells[-1:,:,16:25]))
    left = cells[:,:1,[0,31,30,29,28,27,26,25,24]]
    vertical = np.concatenate((left, cells[:,:,8:17]), axis=1).swapaxes(0,1)
    for rules, dx, dy in ((horizontal,0,1), (vertical,1,0)):
        samples = rules[:,:,:8,None] + np.diff(rules,axis=2)[:,:,:,None]*np.arange(.1,1,.2)[:,None]
        x,y = np.rint(samples.reshape(len(rules),-1,2)).astype(int).transpose(2,0,1)
        profile = np.stack([gray[y+i*dy,x+i*dx] for i in (-5,-2,-1,0,1,2,5)]).astype(float)
        contrast = np.minimum(profile[0],profile[-1]) - profile[1:-1].min(0)
        # Faint or blurred thermal lines can stay below 12 grey levels.
        if (contrast > 6).mean(axis=1).min() < .45:
            return False
    return True


def bounds(mesh, image, count):
    h, w = image.shape[:2]
    cells, amount = mesh['cells'], mesh['amount']
    if (cells.shape not in ((count+1,4,32,2), (count+1,6,32,2)) or
            amount.ndim != 2 or amount.shape[1] != 2 or len(amount) < 4):
        return
    pts = np.vstack((cells.reshape(-1,2), amount))
    if not np.isfinite(pts).all() or pts.min() < 5 or (pts > [w-6,h-6]).any():
        return
    # All four sides must advance consistently, including along curved rules.
    for axis, start, sign in [(0,0,1),(1,8,1),(0,16,-1),(1,24,-1)]:
        side = cells[:,:,(np.arange(9)+start)%32,axis]
        if (sign*np.diff(side,axis=2) <= 0).any():
            return
    if (not np.allclose(cells[:-1,:,24:15:-1], cells[1:,:,:9], atol=2) or
            not np.allclose(cells[:,:-1,8:17], cells[:,1:,[0,31,30,29,28,27,26,25,24]], atol=2)):
        return
    if not printed_rules(cells, image):
        return
    xy = cells.reshape(-1,2) / [w,h]
    return np.r_[xy.min(0), xy.max(0)].tolist()


def controls(folder):
    return {sha256(p.read_bytes()).hexdigest() for p in folder.rglob('*')
            if p.is_file() and p.suffix.lower() in {'.jpg','.jpeg','.png','.webp','.bmp'}}


def control_pixels(folder):
    # Metadata changes (e.g. a WhatsApp upload) can leave decoded pixels identical.
    keys=set()
    for path in folder.rglob('*'):
        if path.is_file() and path.suffix.lower() in {'.jpg','.jpeg','.png','.webp','.bmp'}:
            image=cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_COLOR)
            if image is not None:
                keys.add(sha256(image).hexdigest())
    return keys


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


class TrainingTrace:
    """Publish immutable snapshots to readers while the worker runs."""
    def __init__(self):
        self.queued = perf_counter()
        self.snapshot = dict(status='queued', samples=[])

    def start(self):
        self.wall = perf_counter()
        self.cpu = thread_time()
        self.snapshot = dict(status='running', samples=[], wait_ms=round((self.wall-self.queued)*1000, 3))

    def mark(self, name):
        wall, cpu = perf_counter(), thread_time()
        sample = dict(name=name, wall_ms=round((wall-self.wall)*1000, 3),
                      thread_cpu_ms=round((cpu-self.cpu)*1000, 3))
        self.wall, self.cpu = wall, cpu
        self.snapshot = dict(self.snapshot, samples=[*self.snapshot['samples'], sample])


def evaluate(job, held, seen, mark=lambda name: None):
    d = read(job/'receipt.json')
    if d.get('cache',{}).get('hit'):
        mark('Повторное фото из кеша')
        return dict(reason='duplicate')
    edited = job/'receipt_edited.json'
    if edited.exists():
        final = read(edited)
        d['math_match'] = final.get('math_match') if final.get('job_id')==job.name else False
    reason = rejection(d)
    mark('Проверка итоговой арифметики и качества линий')
    if reason:
        return dict(reason=reason)
    source = sha256((job/'input.bin').read_bytes()).hexdigest()
    mark('Сверка с контрольной выборкой')
    if source in held:
        return dict(reason='control')
    image = cv2.imdecode(np.fromfile(job/'original.png', np.uint8), cv2.IMREAD_COLOR)
    mark('Чтение оригинала')
    with np.load(job/'grid_mesh.npz', allow_pickle=False) as mesh:
        box = bounds(mesh, image, len(d['rows']))
    mark('Проверка сетки по печатным линиям')
    if box is None:
        return dict(reason='mesh_or_clipping')
    key = sha256(image).hexdigest()
    mark('Поиск дубликатов')
    if key in seen:
        return dict(reason='duplicate')
    route = d['geometry']['routing']['decision']
    return dict(tier='SILVER' if route == 'fastest_grid' else 'HARD',
                pixels=key, source=source, box=box, route=route)


def verified(folder, control_dir=ROOT/'data/input'):
    held, seen = controls(control_dir), set()
    seen.update(control_pixels(control_dir))
    for path in sorted(folder.glob('*/'+VERDICT)):
        job = path.parent
        label = read(path)
        if label['tier'] not in ACCEPT:
            continue
        current = evaluate(job, held, seen)
        if current.get('tier') not in ACCEPT or any(current[k] != label.get(k) for k in current):
            continue
        seen.add(current['pixels'])
        image = cv2.imdecode(np.fromfile(job/'original.png', np.uint8), cv2.IMREAD_COLOR)
        if sha256(image).hexdigest() == current['pixels']:
            yield image, np.asarray(current['box'], dtype=np.float32)


class Collector:
    def __init__(self, busy, folder=None, control_dir=ROOT/'data/input'):
        self.folder = folder or output_directory()
        self.memory = Memory(self.folder)
        self.control_dir = control_dir
        self.busy = busy
        self.stop = Event()
        self.queue = Queue()
        self.stats = {}
        self.thread = Thread(target=self.run, daemon=True, name='grid-labels')

    def submit(self, key):
        trace = TrainingTrace()
        self.queue.put((key, trace))
        return trace

    def run(self):
        labels, seen = {}, set()
        try:
            held = controls(self.control_dir)
            self.memory.restore(held)
            backlog = []
            for mesh in self.folder.glob('*/grid_mesh.npz'):
                job = mesh.parent
                path = job/VERDICT
                if path.exists() and not (job/'receipt_edited.json').exists():
                    label = read(path)
                    if label.get('reason') in OCR_REASONS and not label.get('grid_math_policy'):
                        self.submit(job.name)
                        continue
                    labels[job.name] = label
                    if label['tier'] in ACCEPT:
                        seen.add(label['pixels'])
                        if not (job/FILE).exists():
                            backlog.append((job,label))
                elif (job/'receipt.json').exists():
                    self.submit(job.name)
        except Exception:
            logging.exception('Grid dataset initialization failed')
            self.stats = {'error':'initialization'}
            return
        counts = Counter(x['tier'] for x in labels.values())
        reasons = Counter(x['reason'] for x in labels.values() if 'reason' in x)
        excluded = None
        while not self.stop.is_set():
            self.stats = dict(counts=counts.copy(), eligible=len(seen-excluded) if excluded is not None else None,
                              held_out=len(seen & excluded) if excluded is not None else None,
                              reasons=reasons.copy())
            try:
                key, trace = self.queue.get(timeout=.5)
            except Empty:
                if excluded is None and not self.busy.locked():
                    excluded = control_pixels(self.control_dir)
                if backlog and not self.busy.locked():
                    job,label = backlog.pop()
                    try:
                        self.memory.collect(job,label,held)
                    except Exception:
                        logging.exception('OCR backfill failed %s', job)
                continue
            while not self.stop.wait(.2):
                if not self.busy.locked():
                    break
            if self.stop.is_set():
                return
            job = self.folder/key
            start = perf_counter()
            trace.start()
            try:
                old = labels.get(key, {})
                edited = (job/'receipt_edited.json').exists()
                if old and not edited:
                    trace.snapshot = dict(trace.snapshot, status='done', tier=old['tier'], reason=old.get('reason'))
                    continue
                if edited:
                    trace.mark('Проверка ручных правок')
                others = seen - {old['pixels']} if 'pixels' in old else seen
                label = evaluate(job, held, others, trace.mark)
            except Exception:
                trace.mark('Ошибка проверки данных')
                logging.exception('Invalid grid sample %s', key)
                label = dict(reason='invalid_artifacts')
            label['grid_math_policy'] = 1
            label.setdefault('tier','REJECTED')
            sample = None
            if label['tier'] in ACCEPT or (job/'receipt_edited.json').exists():
                try:
                    sample = self.memory.collect(job,label,held)
                    trace.mark('Словарь, шаблон чека и образцы цифр' if sample else 'OCR · образцы не отобраны')
                except Exception:
                    trace.mark('Ошибка подготовки образцов OCR')
                    logging.exception('OCR memory failed %s', job)
            label['ms'] = round((perf_counter()-start)*1000, 3)
            label['samples'] = trace.snapshot['samples']
            try:
                tmp = job/(VERDICT+'.tmp')
                tmp.write_text(json.dumps(label), encoding='utf8')
                tmp.replace(job/VERDICT)
                trace.mark('Сохранение результата отбора')
                trace.snapshot = dict(trace.snapshot, status='done', tier=label['tier'], reason=label.get('reason'),
                                      names=len(sample['names']) if sample else 0,
                                      numbers=len(sample['samples']) if sample else 0,
                                      held_out=bool(sample and excluded and sample['pixels'] in excluded))
                seen.discard(old.get('pixels'))
                if 'pixels' in label:
                    seen.add(label['pixels'])
                if old:
                    counts[old['tier']] -= 1
                    if 'reason' in old:
                        reasons[old['reason']] -= 1
                counts[label['tier']] += 1
                if 'reason' in label:
                    reasons[label['reason']] += 1
                labels[key] = label
            except OSError:
                trace.mark('Ошибка сохранения')
                trace.snapshot = dict(trace.snapshot, status='error')
                logging.exception('Cannot persist grid verdict %s', key)
