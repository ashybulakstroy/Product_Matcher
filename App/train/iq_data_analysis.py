"""Read existing collector verdicts; never modify production artifacts."""
import json
from .iq_input_quality import input_cropped
from collections import Counter
from pathlib import Path


def analyze(folder):
    counts, reasons, routes = Counter(), Counter(), Counter()
    samples, errors = {}, []
    jobs = sorted(Path(folder).glob('*/receipt.json'))
    for receipt in jobs:
        job = receipt.parent
        try:
            d = json.loads(receipt.read_text(encoding='utf-8'))
            if input_cropped(d):
                counts['INPUT_CROPPED'] += 1
                continue
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            errors.append({'job':job.name,'error':str(exc)})
            continue
        path = job / 'grid_training.json'
        if not path.exists():
            counts['PENDING'] += 1
            continue
        try:
            label = json.loads(path.read_text(encoding='utf-8'))
            tier = label['tier']
            if tier not in ('SILVER', 'HARD', 'REJECTED'):
                raise ValueError('unknown tier')
            if (job / 'receipt_edited.json').exists():
                counts['EDITED'] += 1
                continue
            counts[tier] += 1
            if tier == 'REJECTED':
                reasons[label.get('reason', 'unknown')] += 1
                continue
            key = label['pixels']
            if not isinstance(key, str) or not key:
                raise ValueError('missing pixel hash')
            if key in samples:
                counts['DUPLICATE_ACCEPTED'] += 1
                continue
            if not all((job / name).is_file() for name in ('input.bin','original.png','grid_mesh.npz')):
                raise ValueError('missing artifacts')
            samples[key] = tier
            routes[label.get('route', 'unknown')] += 1
        except (OSError, ValueError, KeyError, TypeError) as exc:
            errors.append({'job': job.name, 'error': str(exc)})
    return dict(jobs=len(jobs), counts=dict(counts), reasons=dict(reasons), routes=dict(routes),
                samples=samples, errors=errors)
