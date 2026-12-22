"""Compare the current fast-grid pipeline with the proposed 2x stack.

Variants (all run in the project venv, no installs, no changes to App/grid):

    base    current CPU fast-grid (fp32 PicoDet + fp32 U-Net)
    pico8   PicoDet INT8 (TEMP/bench38_d8.onnx), fp32 U-Net
    unet8   fp32 PicoDet, U-Net INT8 (TEMP/bench38_u8.onnx)
    nopico  geometry directly on the full frame, no PicoDet; else base
    combo   geometry on the full frame; else INT8 PicoDet + INT8 U-Net

The INT8 models are the ones produced by scripts/benchmark_cpu_routes.py prepare.
Nothing is written outside TEMP and reports/.

    .venv\\Scripts\\python.exe scripts\\benchmark_theory_2x.py --limit 20
    .venv\\Scripts\\python.exe scripts\\benchmark_theory_2x.py --all --passes 1
"""
import argparse
import json
import os
import random
import sys
import time
from collections import Counter, defaultdict
from html import escape
from pathlib import Path

TEMP = Path(os.environ.get('TEMP', '.'))
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'App' / 'grid'))

import cv2
import numpy as np
import onnxruntime as ort

import fast_receipt_grid as frg
import printed_rule_grid as grid
import receipt_grid_pipeline as pipeline
from batch_receipt_grid import (FairScanPaper, LongReceiptFallback,
                                model, read_image, unique_cases)
from fast_receipt_grid import FastDetector

DEFAULT_INPUT = Path('C:/Work/Prj_36_OCR2/data/output')
EXCLUDED = {'2707e4be7e664e75a4b1eef7f26e5fb4', '8711fd4316704ae9a5a3b0a4a6501272'}
INT8_PICO = TEMP / 'bench38_d8.onnx'
INT8_UNET = TEMP / 'bench38_u8.onnx'
VARIANTS = ('base', 'pico8', 'unet8', 'nopico', 'combo')
cv2.setNumThreads(4)


def session_options():
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    options.log_severity_level = 3
    options.add_session_config_entry('session.intra_op.allow_spinning', '0')
    options.add_session_config_entry('session.inter_op.allow_spinning', '0')
    return options


def geometry_full(image, begin):
    started = time.perf_counter()
    masks, _ = frg._screen(image)
    screen_ms = pipeline.elapsed(started)
    if masks is None:
        return None
    started = time.perf_counter()
    horizontal, vertical = masks
    shape = horizontal.shape
    rows = grid.mask_rules(horizontal != 0, 0)
    rails = grid.mask_rules(vertical.T != 0, 1)
    fit = grid.select_rules(rows, rails, shape, set())
    trace_ms = pipeline.elapsed(started)
    if not fit or len(fit[1]) != 5:
        return None
    rows, rails, _, error = fit
    for rule in [*rows, *rails]:
        rule.source = rule.source.replace('unet_mask', 'morphology')
    h, w = image.shape[:2]
    roi = [0, 0, w, h]
    result = pipeline.blank_result()
    result.update(roi=roi, route='geometry_full', receipt_length='unknown')
    timings = result['timings_ms']
    start = time.perf_counter()
    rows, rails = grid.refine(image, 0, shape, rows, rails)
    rows = grid.recover_rows(image, 0, shape, rows, rails)
    timings['pixel_refinement'] = pipeline.elapsed(start)
    pipeline._finalize_grid(result, rows, rails, shape, roi, 0, error, [])
    if result['state'] != 'candidate_supported':
        return None
    start = time.perf_counter()
    result['total_row'] = pipeline.total_row(image, result)
    timings['total_row'] = pipeline.elapsed(start)
    if result['total_row']['state'] != 'boxed_candidate':
        return None
    timings['screen'] = screen_ms
    timings['trace'] = trace_ms
    timings['picodet'] = 0.0
    timings['internal_total'] = pipeline.elapsed(begin)
    result['routing'] = {'decision': 'geometry_full', 'screen_ms': screen_ms,
                         'attempt_ms': pipeline.elapsed(begin)}
    return result


def check(base, other):
    if any(base.get(k) != other.get(k) for k in ('state', 'row_count', 'columns')):
        return -1
    if base['total_row']['state'] != other['total_row']['state']:
        return -1
    if not base.get('cells') or not other.get('cells'):
        return 0
    a, b = np.asarray(base['cells']), np.asarray(other['cells'])
    if a.shape != b.shape:
        return -1
    return float(np.linalg.norm(a - b, axis=-1).max())


def build_variants(segmenter, paper, use_int8):
    engine = {
        'det': FastDetector(allow_spinning=False),
        'seg_fp32': segmenter.session.session,
        'seg_int8': None,
        'det_int8': None,
    }
    if use_int8:
        engine['seg_int8'] = ort.InferenceSession(str(INT8_UNET), session_options(),
                                                  providers=['CPUExecutionProvider'])
        engine['det_int8'] = ort.InferenceSession(str(INT8_PICO), session_options(),
                                                  providers=['CPUExecutionProvider'])
        engine['fast_i8'] = FastDetector(allow_spinning=False)
        engine['fast_i8'].session = engine['det_int8']

    def routed(image, begin, det, seg_key):
        segmenter.session.session = engine[seg_key]
        return frg.solve_routed(image, det, segmenter, begin=begin,
                                missing_table_fallback=paper)

    def base(image, begin):
        return routed(image, begin, engine['det'], 'seg_fp32')

    def pico8(image, begin):
        return routed(image, begin, engine['fast_i8'], 'seg_fp32')

    def unet8(image, begin):
        return routed(image, begin, engine['det'], 'seg_int8')

    def fallback(image, begin, det, seg_key, tag):
        result = routed(image, begin, det, seg_key)
        result['full_geometry'] = tag
        return result

    def nopico(image, begin):
        result = geometry_full(image, begin)
        if result is not None:
            result['full_geometry'] = 'hit'
            return result
        return fallback(image, begin, engine['det'], 'seg_fp32', 'fallback')

    def combo(image, begin):
        result = geometry_full(image, begin)
        if result is not None:
            result['full_geometry'] = 'hit'
            return result
        return fallback(image, begin, engine['fast_i8'], 'seg_int8', 'fallback')

    return {'base': base, 'pico8': pico8, 'unet8': unet8,
            'nopico': nopico, 'combo': combo}, engine


def load_files(input_dir, limit, use_all):
    source = Path(input_dir)
    if not source.exists():
        raise SystemExit(f'Нет каталога: {source}')
    cases = [c for c in unique_cases(source) if c['case'] not in EXCLUDED]
    if not use_all:
        cases = cases[:limit]
    files = []
    skipped = 0
    for case in cases:
        image = read_image(case['photo'])
        if image is None or image.min() == 255:
            skipped += 1
            continue
        files.append(case['photo'])
    return files, skipped


def summarize(results, variants):
    rows = []
    for key in variants:
        runs = results[key]
        if not runs:
            continue
        ok = [r for r in runs if 'error' not in r]
        ms = [r['ms'] for r in ok] or [r['ms'] for r in runs]
        routes = Counter(r.get('route', '?') for r in ok)
        diffs = [check(b, r) for b, r in zip(results['base'], runs)
                 if 'error' not in b and 'error' not in r]
        changes = sum(s < 0 for s in diffs) + sum(
            'error' in b or 'error' in r for b, r in zip(results['base'], runs))
        shifts = [s for s in diffs if s >= 0]
        rows.append({
            'variant': key,
            'n': len(runs),
            'median': round(float(np.median(ms)), 1),
            'p95': round(float(np.percentile(ms, 95)), 1),
            'routes': dict(routes),
            'changes': changes,
            'errors': len(runs) - len(ok),
            'max_shift': round(max(shifts), 2) if shifts else 0.0,
            'full_hit': sum(r.get('full_geometry') == 'hit' for r in ok),
        })
    return rows


def paired_speedups(results, variants):
    out = {}
    for key in variants[1:]:
        rows, ratios = [], []
        for base, other in zip(results['base'], results[key]):
            if 'error' in base or 'error' in other or not other.get('ms'):
                continue
            ratio = base['ms'] / other['ms']
            ratios.append(ratio)
            rows.append((base['file'], round(base['ms'], 1), round(other['ms'], 1),
                         round(ratio, 2), base.get('route'), other.get('route')))
        out[key] = {'n': len(ratios), 'median_ratio': round(float(np.median(ratios)), 2)
                    if ratios else 0.0, 'rows': rows}
    return out


def stage_deltas(results, variants):
    names = ('picodet', 'unet', 'screen', 'trace', 'pixel_refinement', 'total_row')
    out = {}
    for key in variants[1:]:
        deltas = defaultdict(list)
        for base, other in zip(results['base'], results[key]):
            if 'error' in base or 'error' in other:
                continue
            before, after = base.get('timing') or {}, other.get('timing') or {}
            for name in names:
                if name in before and name in after:
                    deltas[name].append(after[name] - before[name])
        out[key] = {name: round(float(np.median(values)), 1)
                    for name, values in deltas.items() if values}
    return out


def stage_medians(results, variants):
    stages = ('picodet', 'unet', 'screen', 'trace', 'pixel_refinement', 'total_row')
    out = {}
    for key in variants:
        agg = defaultdict(list)
        for r in results[key]:
            for name, value in (r.get('timing') or {}).items():
                agg[name].append(value)
            routing = r.get('routing') or {}
            if 'screen_ms' in routing:
                agg['screen'].append(routing['screen_ms'])
        out[key] = {name: round(float(np.median(agg[name])), 1)
                    for name in stages if agg.get(name)}
    return out


def write_html(summary, stages, deltas, paired, results, variants, files):
    head = ('<!doctype html><html lang="ru"><meta charset="utf-8">'
            '<title>Grid Maker · проверка 2x</title><style>'
            'body{margin:4%;font:16px system-ui;background:#f4f7f9;color:#173147}'
            'table{background:#fff;border-collapse:collapse;margin:1em 0;width:100%}'
            'td,th{padding:8px 10px;border-bottom:1px solid #dbe5ed;text-align:right}'
            'td:first-child,th:first-child{text-align:left}'
            'th{background:#1d435e;color:#fff}code{background:#e7eef3;padding:1px 4px}'
            'p{max-width:1000px;line-height:1.5}</style>')
    doc = [head, '<h1>Проверка гипотезы 2x</h1>',
           '<p>Все варианты работают в одном процессе, модели загружены один раз, '
           'порядок вариантов на каждом фото перемешан. Время — от чтения файла до '
           'проверки области итога. INT8-модели: <code>bench38_d8.onnx</code> и '
           '<code>bench38_u8.onnx</code> из TEMP, получены штатным '
           '<code>scripts/benchmark_cpu_routes.py prepare</code>. '
           'Сравнение идёт с <code>base</code>; расхождение — смена статуса, числа '
           'строк/столбцов или статуса итога.</p>',
           f'<p>Фото: {len(files)}. Варианты: {", ".join(variants)}.</p>']

    def table(headers, rows):
        return ('<table><tr>' + ''.join(f'<th>{escape(str(x))}</th>' for x in headers)
                + '</tr>' + ''.join('<tr>' + ''.join(f'<td>{escape(str(x))}</td>'
                                                     for x in row) + '</tr>'
                                    for row in rows) + '</table>')

    doc.append('<h2>Итог по вариантам</h2>')
    doc.append(table(['Вариант', 'Фото', 'Медиана, мс', 'P95, мс', 'Расхождения',
                      'Ошибки', 'Макс. сдвиг, px', 'Полная геометрия'],
                     [[r['variant'], r['n'], r['median'], r['p95'], r['changes'],
                       r['errors'], r['max_shift'], r['full_hit']] for r in summary]))
    doc.append('<h2>Парное ускорение относительно base</h2>')
    doc.append(table(['Вариант', 'Фото', 'Медиана base/вариант'],
                     [[k, v['n'], f"{v['median_ratio']:.2f}x"] for k, v in paired.items()]))
    doc.append('<h2>Изменение этапов на тех же фото, мс</h2>')
    names = ('picodet', 'unet', 'screen', 'trace', 'pixel_refinement', 'total_row')
    doc.append(table(['Вариант', *names],
                     [[k, *[deltas[k].get(n, '—') for n in names]] for k in deltas]))
    doc.append('<h2>Этапы, медиана мс</h2>')
    doc.append(table(['Вариант', *names],
                     [[k, *[stages[k].get(n, '—') for n in names]] for k in stages]))
    doc.append('<h2>Маршруты</h2>')
    doc.append(table(['Вариант', 'Маршруты'],
                     [[r['variant'], ', '.join(f'{k}: {v}' for k, v in r['routes'].items())]
                      for r in summary]))
    doc.append('<h2>По фото</h2>')
    rows = []
    for i, name in enumerate(files):
        cells = [name.name]
        for key in variants:
            row = results[key][i]
            cells.append('ошибка' if 'error' in row else round(row['ms'], 1))
        rows.append(cells)
    doc.append(table(['Фото', *variants], rows))
    doc.append('</html>')
    target = ROOT / 'reports' / 'theory_2x.html'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text('\n'.join(doc), encoding='utf8')
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', default=str(DEFAULT_INPUT))
    parser.add_argument('--limit', type=int, default=20)
    parser.add_argument('--all', action='store_true', help='use all unique cases')
    parser.add_argument('--passes', type=int, default=1)
    parser.add_argument('--no-int8', action='store_true', help='skip INT8 variants')
    args = parser.parse_args()

    use_int8 = not args.no_int8 and INT8_PICO.is_file() and INT8_UNET.is_file()
    if not args.no_int8 and not use_int8:
        print('INT8-модели не найдены в TEMP, варианты pico8/unet8/combo пропущены',
              flush=True)
    variants = ('base', 'nopico') if not use_int8 else VARIANTS

    files, skipped = load_files(args.input, args.limit, args.all)
    if not files:
        raise SystemExit('Нет пригодных фотографий')
    print(f'Фото: {len(files)}, пропущено: {skipped}', flush=True)

    segmenter = model()
    paper = LongReceiptFallback(FairScanPaper())
    blank = np.full((512, 384, 3), 255, np.uint8)
    paper.paper_model.locate(blank)
    runners, engine = build_variants(segmenter, paper, use_int8)
    paper.paper_model.locate(blank)
    for detector in (engine['det'], engine.get('fast_i8')):
        if detector is not None:
            detector.table(blank)
    for key in ('seg_fp32', 'seg_int8'):
        if engine.get(key) is not None:
            segmenter.session.session = engine[key]
            pipeline.line_mask(segmenter, blank, 512)
    segmenter.session.session = engine['seg_fp32']
    print('Прогрев выполнен', flush=True)

    results = {key: [] for key in variants}
    rng = random.Random(38)
    for trial in range(args.passes):
        for photo in files:
            image = read_image(photo)
            if image is None:
                continue
            order = list(variants)
            rng.shuffle(order)
            for key in order:
                begin = time.perf_counter()
                try:
                    result = runners[key](image, begin)
                except Exception as exc:
                    ms = pipeline.elapsed(begin)
                    results[key].append({'file': photo.name, 'ms': ms,
                                         'error': str(exc)})
                    print(f'ошибка {key} {photo.name}: {str(exc)[:160]}', flush=True)
                    continue
                ms = pipeline.elapsed(begin)
                results[key].append({
                    'file': photo.name, 'ms': ms,
                    'state': result['state'], 'route': result.get('route'),
                    'row_count': result.get('row_count'),
                    'columns': result.get('columns'),
                    'cells': result.get('cells'),
                    'total_row': result['total_row'],
                    'total_state': result['total_row'].get('state'),
                    'timing': result.get('timings_ms'),
                    'routing': result.get('routing'),
                    'full_geometry': result.get('full_geometry'),
                })
        print(f'проход {trial + 1}/{args.passes}', flush=True)

    summary = summarize(results, variants)
    stages = stage_medians(results, variants)
    deltas = stage_deltas(results, variants)
    paired = paired_speedups(results, variants)
    print('\nВариант  n  медиана  P95  расхождения  ошибки  сдвиг  геометрия')
    for row in summary:
        print(f"{row['variant']:<8}{row['n']:>3}{row['median']:>9.1f}"
              f"{row['p95']:>7.1f}{row['changes']:>12}{row['errors']:>8}"
              f"{row['max_shift']:>8.2f}{row['full_hit']:>10}")
    print('\nПарное ускорение base/вариант:')
    for key, data in paired.items():
        print(f"  {key:<8} n={data['n']:>3} median={data['median_ratio']:.2f}x")
    print('\nИзменение этапов на тех же фото, медиана мс:')
    for key in variants[1:]:
        print(' ', key, deltas.get(key))

    payload = {'files': [f.name for f in files], 'summary': summary,
               'stages': stages, 'deltas': deltas, 'paired': paired, 'data': results}
    raw = TEMP / 'grid38_theory.json'
    raw.write_text(json.dumps(payload), encoding='utf8')
    report = write_html(summary, stages, deltas, paired, results, variants, files)
    print(f'\nJSON: {raw}\nHTML: {report}')


if __name__ == '__main__':
    main()
