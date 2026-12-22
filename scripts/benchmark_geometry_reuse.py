"""Compare production geometry with a fixed Git revision on identical receipts."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import types

import numpy as np
from batch_receipt_grid import (ROOT, FairScanPaper, LongReceiptFallback, grid_runner,
                                model, read_image, unique_cases)
import fast_receipt_grid as fast
import fastest_grid as outer
import printed_rule_grid as grid
import receipt_grid_pipeline as pipeline


def previous(revision):
    modules = []
    for name in ('printed_rule_grid', 'fast_receipt_grid', 'fastest_grid'):
        path = f'App/grid/{name}.py'
        data = subprocess.check_output(['git', 'show', f'{revision}:{path}'], cwd=ROOT)
        module = types.ModuleType('old_' + name)
        sys.modules[module.__name__] = module
        exec(compile(data, path, 'exec'), vars(module))
        modules.append(module)
    rules, route, detector = modules
    route.grid = detector.grid = rules
    detector._candidate = route._candidate
    detector._strokes = route._strokes
    route.AutoDetector = fast.AutoDetector
    return modules


def compare(args):
    old = previous(args.revision)
    versions = [old, (grid, fast, outer)]
    photos = sorted((ROOT/'data/input').glob('WhatsApp*.jpeg'))
    if args.archive:
        photos = [c['photo'] for c in unique_cases(args.archive)]
    records = []
    seg = model()
    paper = LongReceiptFallback(FairScanPaper())
    fields = ('state', 'reasons', 'row_count', 'columns', 'route', 'roi', 'frame_edges',
              'cells', 'rules', 'total_row', 'receipt_length')
    with grid_runner() as (_, det):
        blank = np.zeros((640, 480, 3), np.uint8)
        det.table(blank)
        net = det.fastest
        net.solve(blank)
        for run in range(1 if args.archive else 2):
            for i, path in enumerate(photos):
                pair = {}
                for j in ((0, 1) if (run+i) % 2 else (1, 0)):
                    rules, route, detector = versions[j]
                    sys.modules['printed_rule_grid'] = rules
                    for name in ('refine', 'recover_rows', 'trace'):
                        setattr(pipeline, name, getattr(rules, name))
                    det.fastest = types.SimpleNamespace(
                        solve=types.MethodType(detector.FastestGrid.solve, net))
                    start = time.perf_counter()
                    image = read_image(path)
                    decoded = time.perf_counter()
                    if image is None or (args.archive and image.min() == 255):
                        break
                    begin = time.perf_counter()
                    r = route.solve_routed(image, det, seg, missing_table_fallback=paper)
                    ms = (time.perf_counter() - begin)*1000
                    assert not det.fastest_error, det.fastest_error
                    pair[j] = r
                    records.append(dict(photo=str(path.relative_to(args.archive or ROOT)),
                                        run=run, version=['before','after'][j], core=ms,
                                        total=ms+(decoded-start)*1000, rows=r.get('row_count'),
                                        state=r['state'], decision=r['routing']['decision']))
                if len(pair) == 2:
                    diff = [k for k in fields if pair[0].get(k) != pair[1].get(k)]
                    for key in ('decision','fastest_decision'):
                        if pair[0]['routing'].get(key) != pair[1]['routing'].get(key):
                            diff.append(key)
                    for record in records[-2:]:
                        record['diff'] = diff
    assert records and all('diff' in r for r in records)
    suffix = 'archive' if args.archive else 'wa'
    out = ROOT/'reports'/f'geometry_reuse_{suffix}.json'
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(records, indent=2))
    for version in ('before','after'):
        subset = [r for r in records if r['version'] == version]
        print(version, len(subset), 'diff', sum(bool(r['diff']) for r in subset))
        for key in ('core','total'):
            values = np.array([r[key] for r in subset]).reshape(1 if args.archive else 2,-1)
            print(key, np.percentile(values.mean(axis=0),[0,50,95,100]).round(2))
    if any(r['diff'] for r in records):
        raise SystemExit('Different results')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--revision', default='0d1bd47')
    parser.add_argument('--archive', type=Path)
    compare(parser.parse_args())
