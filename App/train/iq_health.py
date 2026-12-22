"""Offline operational indicators from existing Grid Maker receipts."""
from .iq_input_quality import input_cropped
import json
import math
from collections import Counter
from statistics import median


def analyze_health(folder, min_observations=30, min_success=0.95):
    counts, reasons = Counter(), Counter()
    times, issues, cropped = [], [], []
    for job in sorted(folder.iterdir()):
        if not job.is_dir():
            continue
        path = job / 'receipt.json'
        if not path.is_file():
            if (job / 'error.json').is_file():
                counts['unobserved_errors'] += 1
            continue
        try:
            d = json.loads(path.read_text(encoding='utf-8'))
            if d.get('cache', {}).get('hit'):
                counts['cache'] += 1
                continue
            g = d.get('geometry', {})
            a = g.get('routing', {})
            if 'fastest_ms' not in a:
                counts['not_observed'] += 1
                continue
            if input_cropped(d):
                counts['input_cropped'] += 1
                cropped.append(job.name)
                continue
            counts['attempts'] += 1
            ms = a['fastest_ms']
            if isinstance(ms, (int, float)) and math.isfinite(ms) and ms >= 0:
                times.append(ms)
            if a.get('fastest_error'):
                kind = 'technical_error'
            elif a.get('fastest_decision') == 'invalid_bounds':
                kind = 'invalid_bounds'
            elif a.get('decision') != 'fastest_grid':
                kind = 'fallback'
            elif g.get('state') == 'candidate_supported':
                kind = 'supported'
            elif g.get('state') == 'visible_part_only':
                kind = 'partial'
            else:
                kind = 'unknown_state'
            counts[kind] += 1
            if kind != 'supported':
                reasons[str(a.get('fastest_decision') or kind)] += 1
                issues.append({'job':job.name,'kind':kind,'reason':str(a.get('fastest_error') or a.get('fastest_decision') or kind)})
        except (OSError, ValueError, TypeError, AttributeError) as exc:
            counts['read_errors'] += 1
            issues.append({'job':job.name,'kind':'read_error','reason':str(exc)})
    n = counts['attempts']; ok = counts['supported']; rate = ok/n if n else None
    incomplete = sum(counts[k] for k in ('unobserved_errors','read_errors','unknown_state'))
    if counts['technical_error'] or counts['invalid_bounds']:
        status = 'ATTENTION'
    elif n < min_observations or incomplete:
        status = 'INSUFFICIENT'
    elif rate < min_success:
        status = 'ATTENTION'
    else:
        status = 'NORMAL'
    return dict(status=status, counts=dict(counts), rate=rate, median_route_ms=median(times) if times else None,
                timing_count=len(times), cropped_jobs=cropped, reasons=dict(reasons), issues=issues, min_observations=min_observations,
                min_success=min_success, confirmed_accuracy=None)
