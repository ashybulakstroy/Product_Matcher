"""Independent footer, product-name and numeric OCR workers."""
from App.ocr.performance_deep.live_capture import timed as _deep_timed
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import Event
from time import perf_counter
from .engine import inference_lane, onnx_threads
from .debug_performance import get_debug, report_issue
from .p1_batch import read_batches
from ..config import positive_int, setting

NAME_LANES = ('table_names', 'extra_names', 'extra2_names', 'extra3_names')
NUMERIC_LANES = ('table_numeric', 'extra_numeric')


def _name_lane_count(count):
    if count <= 1 or setting('OCR_SPLIT_ROWS', '1') != '1':
        return 1
    # On short tables Real40 shares the CPU with prices, footer and header.
    # Keep any explicitly configured lane count and the long-table default.
    short = count <= 4 and setting('OCR_REAL40_ENABLE', '1') == '1'
    default = 2 if short else len(NAME_LANES)
    return min(count, len(NAME_LANES), positive_int('OCR_NAME_LANES', default))


def _balanced_groups(cells, lanes):
    """Distribute cells across lanes with roughly equal crop heights."""
    groups = {lane: [] for lane in lanes}
    weights = {lane: 0 for lane in lanes}
    order = {lane: index for index, lane in enumerate(lanes)}
    for cell in sorted(cells, key=lambda c: (-c.image.shape[0], c.row_id, c.column_id)):
        lane = min(lanes, key=lambda name: (weights[name], order[name]))
        weights[lane] += int(cell.image.shape[0])
        groups[lane].append(cell)
    return groups


@_deep_timed("ocr", "App/ocr/cell_mode.py:read_columns")
def read_columns(cells, cell_reader, *, batch_size=8):
    """Overlap names with numbers without sharing mutable recognizer sessions."""
    names = [cell for cell in cells if cell.column_id == 'name']
    numeric = [cell for cell in cells if cell.column_id != 'name']
    if setting('OCR_TABLE_PARALLEL', '1') != '1' or not names or not numeric:
        result, stats = cell_reader(cells, batch_size=batch_size)
        stats['columns_parallel'] = False
        return result, stats

    origin = perf_counter()
    debug = get_debug()

    def recognize(lane, items):
        with inference_lane(lane):
            start = perf_counter()
            try:
                result, stats = cell_reader(items, batch_size=batch_size)
            except Exception as exc:
                report_issue(source='parallel_ocr', operation=lane,
                             kind='lane_exception', error=exc, fallback='batch')
                # Retry only the failed column group; keep the other result.
                result, stats = read_batches(items, batch_size=batch_size)
                stats.update(cell_fallback=len(items),
                             column_error=f'{type(exc).__name__}: {exc}')
            end = perf_counter()
            timing = {'start_ms': round((start-origin)*1000, 3),
                      'end_ms': round((end-origin)*1000, 3),
                      'wall_ms': round((end-start)*1000, 3),
                      'onnx_threads': onnx_threads()}
            if debug is not None:
                debug.add_lane(lane, timing['wall_ms'],
                               status='batch_fallback' if stats.get('column_error') else 'ok',
                               error=stats.get('column_error'))
            return result, stats, timing

    name_count = _name_lane_count(len(names))
    numeric_count = 1
    if len({cell.row_id for cell in numeric}) >= 5 and setting('OCR_SPLIT_ROWS', '1') == '1':
        numeric_count = 2
    groups, field_lanes = {}, {'names': [], 'numeric': []}
    for field, items, lanes in (
            ('names', names, NAME_LANES[:name_count]),
            ('numeric', numeric, NUMERIC_LANES[:numeric_count])):
        for lane, group in _balanced_groups(items, lanes).items():
            if group:
                groups[lane] = group
                field_lanes[field].append(lane)

    def collect(field):
        lanes = field_lanes[field]
        results, stats, timing = futures[lanes[0]].result()
        for lane in lanes[1:]:
            more, other, second = futures[lane].result()
            results.update(more)
            for key in ('requested','cell_calls','cell_fallback','batch_calls','multiline_fallback',
                        'batch_fallback','errors','numeric_roi_ms','numeric_roi_crop_ms',
                        'numeric_currency_removed','numeric_roi_changed','numeric_roi_skipped',
                        'numeric_roi_skipped_cells','numeric_roi_currency_skipped_cells'):
                if key in other:
                    stats[key] = stats.get(key, type(other[key])()) + other[key]
            if other.get('column_error'):
                stats['errors'].append(other['column_error'])
            timing = dict(timing, start_ms=min(timing['start_ms'],second['start_ms']),
                          end_ms=max(timing['end_ms'],second['end_ms']))
        timing['wall_ms'] = round(timing['end_ms']-timing['start_ms'],3)
        return results, stats, timing

    with ThreadPoolExecutor(max_workers=len(groups), thread_name_prefix='table-ocr') as executor:
        futures = {lane:executor.submit(copy_context().run, recognize, lane, items)
                   for lane,items in groups.items()}
        name_results, name_stats, name_time = collect('names')
        numeric_results, numeric_stats, numeric_time = collect('numeric')

    # Keep ROI budgets and measurements exclusively from the numeric workers.
    # Their CPU preparation is no longer delayed by the product-name recognition.
    stats = dict(numeric_stats)
    stats['worker_timings'] = {lane:f.result()[2] for lane,f in futures.items()}
    for key in ('requested', 'cell_calls', 'cell_fallback', 'batch_calls',
                'multiline_fallback', 'batch_fallback'):
        stats[key] = numeric_stats.get(key, 0) + name_stats.get(key, 0)
    stats['errors'] = numeric_stats.get('errors', []) + name_stats.get('errors', [])
    for group, group_stats in (('names', name_stats), ('numeric', numeric_stats)):
        if group_stats.get('column_error'):
            stats['errors'].append(f"{group}: {group_stats['column_error']}")
    stats.update(columns_parallel=True, column_timings={'names':name_time, 'numeric':numeric_time},
                 names_wall_ms=name_time['wall_ms'], numeric_wall_ms=numeric_time['wall_ms'],
                 column_overlap_ms=round(max(0, min(name_time['end_ms'],numeric_time['end_ms']) -
                                                 max(name_time['start_ms'],numeric_time['start_ms'])), 3))
    # Preserve original request order so downstream tie-breaking is deterministic.
    combined = {**name_results, **numeric_results}
    return {(c.row_id,c.column_id):combined[(c.row_id,c.column_id)] for c in cells}, stats


@_deep_timed("ocr", "App/ocr/cell_mode.py:read_parallel")
def read_parallel(cells, footer_reader, cell_reader, *, batch_size=8, ordinal_reader=None):
    started = Event()
    _debug=get_debug()
    def footer():
        with inference_lane('footer'):
            started.set()
            begin = perf_counter()
            result = footer_reader()
            result['wall_ms'] = round((perf_counter()-begin)*1000, 3)
            return result
    def table():
        started.wait()
        begin = perf_counter()
        result, stats = read_columns(cells, cell_reader, batch_size=batch_size)
        stats['table_wall_ms'] = round((perf_counter()-begin)*1000, 3)
        return result, stats
    with ThreadPoolExecutor(max_workers=3 if ordinal_reader else 2, thread_name_prefix='receipt-ocr') as executor:
        footer_future = executor.submit(copy_context().run, footer)
        table_future = executor.submit(copy_context().run, table)
        if ordinal_reader:
            ordinal_future = executor.submit(copy_context().run, ordinal_reader)
        try:
            readouts, stats = table_future.result()
        except Exception as exc:
            report_issue(source='parallel_ocr',operation='table_lane',
                         kind='lane_exception',error=exc,
                         fallback='batch')
            readouts, stats = read_batches(cells, batch_size=batch_size)
            stats.update(mode='batch_fallback', cell_fallback=len(cells),
                         cell_error=f'{type(exc).__name__}: {exc}')
        try:
            footer_result = footer_future.result()
            stats['footer_lane_wall_ms'] = footer_result['wall_ms']
            stats['footer_wall_ms'] = footer_result.get('footer_read_ms',footer_result['wall_ms'])
            if 'candidate_read_ms' in footer_result:
                stats['v5_candidate_wall_ms'] = footer_result['candidate_read_ms']
        except Exception as exc:
            report_issue(source='parallel_ocr',operation='footer_lane',
                         kind='lane_exception',error=exc,
                         fallback='legacy_footer')
            # Retry independently in the legacy footer route after table assembly.
            footer_result = None
            stats['footer_error'] = f'{type(exc).__name__}: {exc}'
        if ordinal_reader:
            # Propagate numbering failures, even when the other lanes succeeded.
            stats['ordinal_wall_ms'] = ordinal_future.result()
    stats['parallel_lanes'] = 1 + (len(stats.get('worker_timings', {})) or 1)
    if ordinal_reader:
        stats['parallel_lanes'] += 1
    if _debug is not None:
        _debug.add_lane('table',stats.get('table_wall_ms'),
                        status='batch_fallback' if stats.get('mode')=='batch_fallback' else 'ok')
        _debug.add_lane('footer',stats.get('footer_wall_ms'),
                        status='error' if footer_result is None else 'ok',
                        error=stats.get('footer_error'))
    return readouts, stats, footer_result
