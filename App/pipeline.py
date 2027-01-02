"""Receipt processing: detected physical grid defines every OCR cell."""
# GRID_ABORT_DIAGNOSTICS_V1
from App import grid_abort_diagnostics_v1 as _grid_diag
import base64
import re
import time
import uuid
import json
from decimal import Decimal, InvalidOperation

import cv2
import numpy as np
from PIL import Image, ImageOps
from io import BytesIO

from .geometry.service import build_grid, cell_crop, cell_polygon
from .ocr.engine import read_cell, read_full, read_line
from .ocr.p1_batch import BatchCell, read_batches, read_cells
from .ocr.cell_mode import read_parallel
from .ocr.e4_adaptive_early import adaptive_collect, make_early_snapshot, compare_early_final
from .ocr.e4_fast_gate import primary_consistency, prioritize_suspects
from .ocr.p1_numbers import parse_number
from .ocr.vat_marker_strict_v1 import vat_marker as _vat_marker_strict
from .ocr.numeric_roi import crop_numeric_ink, prepare_numeric_input
from .ocr.price_candidate import prepare_price_candidate
from .ocr.p1_recovery import recover_invalid_and_rows, recover_total_mismatch
from .ocr.p1_double_retry import retry_suspect_cells
from .ocr.e5_tesseract import recover_with_tesseract
from .ocr.e4_math_target import select_math_targets
from .ocr.experiment_matrix import CandidateBook, solve_matrix
from .ocr.experiment_original import OriginalNumericCache
from .ocr.experiment_footer import scan_footer
from .ocr.footer_line_guided_v1 import guide_from_grid, attempt_focused_footer
from .ocr.experiment_vat import scan_printed_vat, seed_printed_vat, observed_vat_text
from .ocr.experiment_models import ExperimentModelPool
from .ocr.experiment_rec_trace import RecTracker, activate, deactivate, rec_scope, current_trace, current_inputs
from .ocr.experiment_auto import auto_apply_consensus
from .config import positive_int, setting, ROOT, output_directory, display_path
from .ocr.ocr_performance import OCRPerformance
from .ocr.debug_performance import (activate_telemetry, deactivate_telemetry,
    bind_profile, get_debug, report_issue)


def number(text):
    # P1: reject ambiguous/malformed digits instead of silently deleting OCR characters.
    return parse_number(text)


def _check_partial_integers(cells, readouts, footer, crops):
    """Recheck only missing numbers before discarding the entire CNN batch."""
    if not (footer and footer.get('boxed') and crops and
            (footer.get('lines') or [{}])[0].get('confidence',0)>=.90):
        return None
    values = {}
    missing = {}
    for cell in cells:
        if cell.column_id not in ('quantity','price'):
            continue
        key = cell.row_id, cell.column_id
        value = number(readouts[key]['text'])
        if value is None or value<=0:
            if key not in crops or readouts[key].get('model_id')=='thermal_cnn':
                return None
            missing[key] = crops[key]
        else:
            values[key] = value
    if not 1<=len(missing)<=10:
        return None
    evidence = collect_v5_candidates(missing)
    if evidence['errors']:
        return None
    for obs in evidence['observations']:
        key = obs['row_id'],obs['field']
        value = number(obs['text'])
        if (key not in missing or not value or value<=0 or (obs.get('confidence') or 0)<.55
                or (key[1]=='price' and value!=value.to_integral_value())
                or (key in values and values[key]!=value)):
            return None
        values[key] = value
    if not missing.keys() <= values.keys():
        return None
    total = sum(q*values[r,'price'] for (r,f),q in values.items() if f=='quantity')
    # No edits here. The regular E4/VAT validation still has to accept each
    # replacement based on observed evidence before updating the receipt.
    return evidence if total==number(footer['total']) else None


def _verify_integer_reads(cells, readouts, footer, stats, on_price, crops=None):
    """Require an independently printed total before retaining CNN integers."""
    selected = [c for c in cells if c.column_id in ('quantity','price') and
                readouts[c.row_id,c.column_id].get('model_id') == 'thermal_cnn']
    if not selected:
        return
    expected = number((footer or {}).get('total'))
    amount = Decimal(0)
    for cell in cells:
        if cell.column_id != 'quantity':
            continue
        q, p = (number(readouts[cell.row_id,k]['text']) for k in ('quantity','price'))
        if q is None or p is None or q <= 0 or p <= 0:
            break
        amount += q*p
    else:
        if expected == amount and footer.get('boxed'):
            stats['cnn_verified'] = len(selected)
            return
    if crops and len(selected)>3:
        evidence = _check_partial_integers(cells,readouts,footer,crops)
        if evidence:
            stats.update(cnn_verified=len(selected),cnn_targeted=len(evidence['attempted']))
            return evidence
    from .ocr.engine import inference_lane
    start = time.perf_counter()
    with inference_lane('table_numeric'):
        checked, _ = read_cells(selected, on_price=on_price)
    readouts.update(checked)
    stats.update(cnn_rechecked=len(selected), cnn_recheck_ms=round((time.perf_counter()-start)*1000,3))


def has_multiple_consistent_footer_values(matrix):
    """Only flag distinct totals that belong to complete matrix solutions."""
    values = {number(solution.get('footer')) for solution in matrix.get('solutions', [])}
    values.discard(None)
    return len(values) > 1


def log_budget_events(log, stats, stage):
    if not stats:
        return
    skipped = stats.get('numeric_roi_skipped_cells', [])
    currency_skipped = stats.get('numeric_roi_currency_skipped_cells', [])
    if stats.get('numeric_roi_crop_exceeded') or skipped:
        log.append({'type':'budget', 'stage':stage, 'kind':'crop',
                    'limit_ms':stats['numeric_roi_crop_budget_ms'],
                    'elapsed_ms':stats['numeric_roi_crop_ms'],
                    'exceeded':stats['numeric_roi_crop_exceeded'], 'skipped_cells':skipped,
                    'message':f"{stage}: подготовка {stats['numeric_roi_crop_ms']:.3f} мс "
                              f"при лимите {stats['numeric_roi_crop_budget_ms']} мс, "
                              f"пропущено ячеек: {len(skipped)}."})
    if stats.get('numeric_roi_budget_exceeded') or currency_skipped:
        log.append({'type':'budget', 'stage':stage, 'kind':'total',
                    'limit_ms':stats['numeric_roi_budget_ms'],
                    'elapsed_ms':stats['numeric_roi_ms'],
                    'exceeded':stats['numeric_roi_budget_exceeded'],
                    'skipped_cells':currency_skipped,
                    'message':f"{stage}: общий бюджет {stats['numeric_roi_ms']:.3f} мс "
                              f"при лимите {stats['numeric_roi_budget_ms']} мс, "
                              f"пропущено проверок валюты: {len(currency_skipped)}."})


def log_retry_details(log, recovery, stage):
    labels = {'quantity':'количество', 'price':'цена', 'printed_total':'сумма строки'}
    for attempt in recovery.get('details', []):
        field = labels.get(attempt['column_id'], attempt['column_id'])
        outcome = 'принято' if attempt['accepted'] else 'оставлено исходное значение'
        log.append({'type':'retry', 'stage':stage, **attempt,
                    'message':f"{stage}: строка {attempt['row_id']}, {field}: "
                              f"«{attempt['original_text']}» → «{attempt['alternative_text']}»; {outcome}."})



def _save_png(path,image):
    ok, encoded = cv2.imencode('.png',image)
    if not ok:
        raise ValueError('Не удалось сохранить изображение')
    path.write_bytes(encoded)


def png(image):
    ok, data = cv2.imencode('.png', image)
    if not ok: raise ValueError('Не удалось сохранить изображение')
    return 'data:image/png;base64,' + base64.b64encode(data).decode('ascii')


def is_footer_label(text):
    """Identify an observed total label; it is evidence, not a grid line."""
    text = str(text or '').strip().casefold()
    if re.fullmatch(r'total\s*[:.]?', text):
        return True
    text = text.translate(str.maketrans({'қ':'к', 'ғ':'г', 'і':'и',
                                         'k':'к', 'o':'о', 'p':'р', 'c':'с',
                                         'a':'а', 'e':'е', 'b':'в', 'h':'н'}))
    text = re.sub(r'[^а-яёa-z]', '', text)
    return text in {'корытынды', 'жиыны', 'барлыгы', 'барлыгысы',
                    'итог', 'итого', 'всего'}


def recover_tax_below_grid(image, rect, columns, row_id):
    """Read a visible VAT row below the detected grid without inventing a line."""
    if rect.method != 'original_cells' or not {'name', 'quantity', 'price'} <= columns.keys():
        return None
    grid = rect.info['source_grid']
    if len(grid['horizontal']) < 3:
        return None
    height, width = image.shape[:2]
    last = grid['horizontal'][-1]
    gaps = np.diff([rule.position for rule in grid['horizontal']])
    band_height = max(12, min(80, round(float(np.median(gaps[-4:])) * .75)))

    def observed_band(field, *, start=2, end_col=None):
        col = columns[field]
        right_col = col+1 if end_col is None else end_col
        left = int(grid['vertical'][col].eval((last.position-height/2)/height)) + 2
        right = int(grid['vertical'][right_col].eval((last.position-height/2)/height)) - 2
        left, right = max(0, left), min(width, right)
        if right-left < 4:
            return None
        x = np.arange(left, right)
        baseline = np.asarray(last.eval((x-width/2)/width))
        mx = np.broadcast_to(x, (band_height, len(x))).astype(np.float32)
        my = (baseline[None,:] + np.arange(start, start+band_height)[:,None]).astype(np.float32)
        if my.min() < 0 or my.max() >= height:
            return None
        crop = cv2.remap(image, mx, my, cv2.INTER_CUBIC,
                         borderMode=cv2.BORDER_CONSTANT, borderValue=(255,255,255))
        corners = [[round(float(mx[y,x]),2), round(float(my[y,x]),2)]
                   for y,x in ((0,0),(0,-1),(-1,-1),(-1,0))]
        return crop, corners

    name_band = observed_band('name')
    if name_band is None:
        return None
    name = read_line(name_band[0])
    if not name or name['confidence'] < .65 or not _vat_marker_strict(name['text'], require_rate=True):
        return None
    # The total label can cross the number/name column boundary. Read both
    # together below the VAT band and require a known, observed footer word.
    footer_band = observed_band('number', start=band_height,
                                end_col=columns['name']+1)
    if footer_band is None:
        return None
    marker = read_line(footer_band[0])
    if not marker or marker['confidence'] < .65 or not is_footer_label(marker['text']):
        return None
    cells = {}
    numeric_crops = {}
    for field in ('name', 'quantity', 'price'):
        band = name_band if field == 'name' else observed_band(field)
        if band is None:
            return None
        price_roi = None
        prepared = band[0]
        if field == 'price':
            prepared, price_roi = prepare_numeric_input(prepared, field)
        result = name if field == 'name' else read_line(prepared)
        if not result or result['confidence'] < .65:
            return None
        if field != 'name' and number(result['text']) is None:
            return None
        if field != 'name':
            numeric_crops[field] = band[0]
        box = band[1]
        cells[field] = {'text':result['text'], 'confidence':result['confidence'],
                        'bbox':[min(p[0] for p in box),min(p[1] for p in box),
                                max(p[0] for p in box),max(p[1] for p in box)],
                        'source_bbox':box, 'cell_id':f'{row_id}-{field}',
                        'row_id':row_id, 'column_id':field, 'blocks':[],
                        'strategy':'visible_tax_below_grid'}
        if price_roi is not None:
            cells[field]['numeric_roi'] = price_roi
    cells['number'] = {'text':'', 'confidence':None, 'derived':True, 'blocks':[],
                       'source_bbox':[], 'row_id':row_id, 'column_id':'number'}
    q,p = number(cells['quantity']['text']),number(cells['price']['text'])
    bottom = int(max(point[1] for cell in cells.values() for point in cell['source_bbox']) + 1)
    return {'row_id':row_id, 'kind':'tax', 'cells':cells, 'line_total':str(q*p),
            'printed_line_total':None, 'printed_line_match':None}, bottom, marker, numeric_crops


def process(data, publish=None, job_id=None, *, rectify=False):
    tracker=RecTracker()
    token=activate(tracker)
    telemetry_token=activate_telemetry(job_id)
    from .ocr.performance_deep.live_capture import activate as deep_activate, deactivate as deep_deactivate
    deep_token=deep_activate(setting('LOG_LEVEL','INFO').strip().upper()=='DEBUG')
    try:
        return _process_job(data,publish,job_id,rectify=rectify,rec_tracker=tracker)
    finally:
        deep_deactivate(deep_token)
        deactivate_telemetry(telemetry_token)
        deactivate(token)


@_grid_diag.job
def _process_job(data, publish=None, job_id=None, *, rectify=False, rec_tracker):
    if job_id is None:
        job_id = uuid.uuid4().hex
    if not re.fullmatch(r'[a-f0-9]{32}', job_id):
        raise ValueError('Некорректный идентификатор задания')
    output_dir = output_directory()
    job_dir = output_dir / job_id
    if job_dir.exists() and ((job_dir / 'input.bin').exists() or not (job_dir / 'upload.bin').is_file()):
        raise FileExistsError(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)
    _grid_diag.bind(job_dir)
    profile = OCRPerformance(publish)
    bind_profile(profile, job_id)
    profile.processing_log = []
    try:
        profile.phase('Сохранение исходного изображения')
        (job_dir/'input.bin').write_bytes(data)
        result = _process(data, profile, job_dir, rectify)
        profile.phase('Сохранение результата')
        if result.get('original'):
            (job_dir/'original.png').write_bytes(base64.b64decode(result['original'].split(',', 1)[1]))
    except Exception as exc:
        if (job_dir/'e4_early_result.json').is_file():
            profile.publish({'e4_background_verification':'failed'})
        report_issue(source='pipeline',operation=profile.name or 'unknown',
                     kind='uncaught_exception',error=exc,fallback='none')
        failure_profile = profile.finish()
        debug_perf=get_debug()
        if debug_perf is not None:
            failure_profile['debug']=debug_perf.finish(rec_tracker.export())
            failure_profile['debug'].setdefault('configuration', {}).setdefault('log_level', 'DEBUG')
        profile.processing_log.append({'type':'error', 'stage':'Обработка',
                                       'message':f'Обработка завершилась ошибкой: {type(exc).__name__}: {exc}'})
        failure_profile['budget_events'] = [event for event in profile.processing_log if event['type'] == 'budget']
        (job_dir/'performance_profile.json').write_text(json.dumps(failure_profile, ensure_ascii=False, indent=2), encoding='utf-8')
        (job_dir/'processing_log.json').write_text(json.dumps(profile.processing_log, ensure_ascii=False, indent=2), encoding='utf-8')
        (job_dir/'error.json').write_text(json.dumps({'error':str(exc)}, ensure_ascii=False, indent=2), encoding='utf-8')
        if setting('LOG_LEVEL','INFO').strip().upper()=='DEBUG' and failure_profile['wall_ms']>2000:
            try:
                from .ocr.performance_deep.runtime_export import export as export_performance
                export_performance(job_dir,rec_tracker)
            except Exception as diagnostic_error:
                import logging
                logging.getLogger(__name__).warning('problem_performance export failed: %s', diagnostic_error)
        raise
    result['rec_trace']=rec_tracker.export()
    for item in result.get('processing_log',[]):
        if item.get('type') == 'error':
            report_issue(source='processing_log',operation=str(item.get('stage','pipeline')),
                         kind='caught_pipeline_error',context={'message':str(item.get('message',''))[:250]})
    performance = profile.finish()
    debug_perf=get_debug()
    if debug_perf is not None:
        performance['debug']=debug_perf.finish(result['rec_trace'])
    result['performance'] = performance
    result['job_id'] = job_id
    result['job_directory'] = display_path(job_dir)
    result['performance_file'] = f"{result['job_directory']}/performance_profile.json"
    result['processing_log_file'] = f"{result['job_directory']}/processing_log.json"
    result['timings']['total_s'] = round(performance['wall_ms']/1000, 3)
    if result.get('e4_adaptive', {}).get('enabled'):
        performance['e4_adaptive'] = result['e4_adaptive']
        early_path = job_dir/'e4_early_result.json'
        if early_path.is_file():
            comparison = compare_early_final(json.loads(early_path.read_text(encoding='utf-8')), result)
            comparison['snapshot_created_ms'] = comparison['first_elapsed_ms']
            comparison['first_elapsed_ms'] = result['e4_adaptive']['first_elapsed_ms']
            result['e4_early_comparison'] = comparison
            (job_dir/'e4_early_comparison.json').write_text(
                json.dumps(comparison, ensure_ascii=False, indent=2), encoding='utf-8')
            profile.publish({'e4_background_verification':'done',
                             'e4_verification_change_count':comparison['changed_count']})
    performance['budget_events'] = [event for event in result['processing_log'] if event['type'] == 'budget']
    (job_dir/'performance_profile.json').write_text(json.dumps(performance, ensure_ascii=False, indent=2), encoding='utf-8')
    (job_dir/'processing_log.json').write_text(json.dumps(result['processing_log'], ensure_ascii=False, indent=2), encoding='utf-8')
    # E1 metadata is stored beside receipt.json; raw ROIs remain in RAM only.
    result['numeric_experiment_file'] = f"{result['job_directory']}/numeric_experiment.json"
    experiment_payload = {key:result.get(key) for key in
                          ('numeric_candidate_book','numeric_matrix','original_roi_experiment',
                           'footer_variant_attempts','vat_evidence','printed_vat',
                           'numeric_auto_corrections','rec_trace')}
    experiment_payload['model_ensemble'] = (result.get('geometry',{})
                                            .get('numeric_experiment',{})
                                            .get('model_ensemble'))
    (job_dir/'numeric_experiment.json').write_text(
        json.dumps(experiment_payload, ensure_ascii=False), encoding='utf-8')
    receipt = {key:value for key,value in result.items() if key not in ('original', 'rectified')}
    # Workspace writes the complete receipt atomically after catalog matching.
    if getattr(publish,'file_images',False) is not True:
        (job_dir/'receipt.json').write_text(json.dumps(receipt, ensure_ascii=False), encoding='utf-8')
    if setting('LOG_LEVEL','INFO').strip().upper()=='DEBUG' and performance['wall_ms']>2000:
        try:
            from .ocr.performance_deep.runtime_export import export as export_performance
            diagnostic_path=export_performance(job_dir,rec_tracker)
            if diagnostic_path is not None:
                result['problem_performance']={'report':display_path(diagnostic_path)}
                receipt['problem_performance']=result['problem_performance']
                (job_dir/'receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
        except Exception as exc:
            import logging
            logging.getLogger(__name__).warning('problem_performance export failed: %s',exc)
    return result


# ADAPTIVE_DETECTOR_ROUTING_V1
@_grid_diag.observe('App/pipeline.py:_process')
def _process(data, profile, job_dir, rectify):
    from .geometry import detector_routing_v1 as _route
    _mode=setting('OCR_GRID_ROUTE_V1','auto')
    # Never bypass V2 unless the existing anomaly guard is enabled.
    if setting('OCR_GRID_ANOMALY_V3','1')!='1': _mode='legacy'
    _state,_token=_route.start(_mode, int(setting('OCR_GRID_ROUTE_MIN_H','10')))
    _retry=None
    try:
        try:
            result=_process_route_body(data,profile,job_dir,rectify)
        except (ValueError,cv2.error) as exc:
            _grid_diag.caught(locals(), 'App/pipeline.py:_process:L313')
            if not _route.can_retry(): raise
            _route.record('legacy_retry',reason=str(exc))
            _retry=str(exc)
            # Only a pre-product-OCR error may enter this branch.
            # Keep prior diagnostics under a distinct name, never publish partial rows.
            for _filename in ('grid_anomaly.json','grid_anomaly_initial.png','rectified.png'):
                _p=job_dir/_filename
                if _p.exists(): _p.replace(job_dir/('routing_trial_'+_filename))
            _state.mode='legacy'; _state.candidate_used=False
            result=_process_route_body(data,profile,job_dir,rectify)
        result.setdefault('geometry',{})['detector_routing_v1']={'requested_mode':_mode,'final_mode':_state.mode,'events':_state.events,'legacy_retry':_retry}
        return _grid_diag.ret((result), locals(), 'App/pipeline.py:_process:L325')
    finally:
        try:
            (job_dir/'detector_routing.json').write_text(__import__('json').dumps({'requested_mode':_mode,'final_mode':_state.mode,'events':_state.events,'legacy_retry':_retry},ensure_ascii=False,indent=2),encoding='utf-8')
        except OSError:
            _grid_diag.caught(locals(), 'App/pipeline.py:_process:L329')
            pass  # diagnostic persistence must not mask original exception
        finally:
            _route.end(_token)


@_grid_diag.observe('App/pipeline.py:_process_route_body')
def _process_route_body(data, profile, job_dir, rectify):
    started = time.perf_counter()
    e4_enabled = setting('OCR_E4_ENABLE','1') == '1'
    adaptive_enabled = e4_enabled and setting('OCR_E4_ADAPTIVE','1') == '1'
    adaptive_info = {'enabled':adaptive_enabled, 'first_ready':False,
                     'first_elapsed_ms':None, 'probes_before_first':None, 'early_solver_checks':0}
    if adaptive_enabled:
        profile.publish({'e4_adaptive_enabled':True})
    processing_log = profile.processing_log
    profile.phase('Подготовка и ориентация изображения')
    with Image.open(BytesIO(data)) as photo:
        if photo.width * photo.height > 25_000_000: raise ValueError('Слишком большое изображение')
        rgb = ImageOps.exif_transpose(photo).convert('RGB')
        reuse_png = (photo.format=='PNG' and photo.mode=='RGB' and not photo.info
                     and data.endswith(bytes.fromhex('0000000049454e44ae426082')))
    image = cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR)
    original_image = image
    cv2.setNumThreads(positive_int('OCR_OPENCV_THREADS', 2))
    debug_perf=get_debug()
    if debug_perf is not None:
        debug_perf.capture_runtime(image.shape)
    if setting('OCR_LIVE_TOTAL_RING_V1','0') == '1':
        profile.publish({'live_total_ring_enabled':True})
    _grid_diag.begin()
    profile.phase('Поиск физической сетки')
    from .geometry import detector_routing_v1 as _route
    from .grid.web_adapter import build
    image, rect, overlay, geometry = build(image, rectify)
    training_mesh = geometry.pop('_training_mesh', None)
    start_header = getattr(profile.publish, 'start_header', None)
    if start_header is not None and training_mesh is not None:
        start_header(image, training_mesh[0][0])
    capture = getattr(profile.publish, 'capture_grid', None)
    if capture is not None and training_mesh is not None:
        if getattr(profile.publish,'file_images',False) is True:
            profile.publish.receipt_mesh = training_mesh
        mapping = rect.info.get('cell_mesh', rect)
        capture(image, mapping.map_x, mapping.map_y, mapping.xs, mapping.ys,
                rect.info.get('amount_polygon'))
    profile.phase('Подготовка OCR и чтение ячеек')
    rows, numeric_issues = [], []
    xs, ys = list(map(round, rect.xs)), list(map(round, rect.ys))
    footer_focus_guide = guide_from_grid(rect, image.shape)
    columns = (dict(number=0, name=1, quantity=2, price=3) if len(xs)==5 else
               dict(number=0, name=1, quantity=4, price=3, printed_total=5))
    processing_log.append(dict(type='operation',stage='Построение сетки',
        message=f"Grid Maker · {geometry['route']} · {geometry['timings_ms']['internal_total']:.1f} мс"))
    def verify_ordinals():
        ordinal_start = time.perf_counter()
        from .geometry.ordinal_grid_recovery import inspect_ordinals, save_ordinal_debug, reread_ordinals
        from .ocr.engine import _LAST_REC_MODEL
        def _read_ordinal(cell, row):
            _t = time.perf_counter()
            with rec_scope([(row,'number')], 'grid_printed_ordinal'):
                _value = dict(read_line(cell) or {})
            return {**_value, 'model_id':_LAST_REC_MODEL.get(),
                    'wall_ms':round((time.perf_counter()-_t)*1000,3)}
        from .ocr.thermal_digits import read_ordinal
        from .ocr.experiment_rec_trace import record_rec
        from types import SimpleNamespace
        def primary_ordinal(cell, row):
            start = time.perf_counter()
            try:
                digit = read_ordinal(cell)
            except (OSError, ValueError, KeyError, cv2.error):
                digit = None
            elapsed = (time.perf_counter()-start)*1000
            if digit:
                with rec_scope([(row,'number')], 'grid_printed_ordinal'):
                    record_rec(model='thermal_cnn', ms=elapsed, image=cell,
                               result=SimpleNamespace(txts=[digit['text']], scores=[digit['confidence']]))
                if digit['confidence'] >= .95 and digit['text'] == str(row):
                    return dict(digit, wall_ms=round(elapsed, 3))
            # Confirm any possible grid shift with the original reader.
            return _read_ordinal(cell, row)
        _ordinals, _ordinal_crops = inspect_ordinals(rect, columns.get('number'), cell_crop, primary_ordinal)
        _ordinal_trace = {'initial':_ordinals,'status':_ordinals['status'],'attempts':[]}
        _ordinal_file = job_dir/'grid_ordinals.json'
        def _save_ordinals():
            _ordinal_file.write_text(json.dumps(_ordinal_trace,ensure_ascii=False,indent=2),encoding='utf-8')
        _final = _ordinals
        _needs_reread = _ordinals['status'] != 'consistent' or bool(_ordinals.get('unknown'))
        if _needs_reread:
            _reread = reread_ordinals(_ordinals['observations'], _ordinal_crops, _read_ordinal)
            _reread['elapsed_ms'] = round((time.perf_counter()-ordinal_start)*1000, 3)
            _ordinal_trace['reread'] = {k:v for k,v in _reread.items() if k != 'observations'}
            _ordinal_trace['attempts'] = _reread.get('reread_attempts', [])
            _final = _reread
        if _final['status'] == 'mismatch':
            save_ordinal_debug(job_dir, _final, _ordinal_crops)
            _ordinal_trace['status'] = 'review'
            geometry['warnings'].append('Печатные номера не совпадают с сеткой. Проверьте строки чека.')
        else:
            _ordinal_trace['status'] = _final['status']
        _ordinal_trace['final'] = _final
        geometry['printed_ordinals'] = _ordinal_trace
        _save_ordinals()
        if _ordinal_trace['status'] == 'review' and _final.get('consistent_shift'):
            raise ValueError('Печатная нумерация подтверждает пропуск строк, но восстановление сетки не подтверждено. '
                             'Подробности: grid_ordinals.json, problem_grid_numbers/initial.html')
        return round((time.perf_counter()-ordinal_start)*1000,3)
    ordinal_reader = verify_ordinals if setting('OCR_GRID_ORDINAL_CHECK','1') == '1' else None
    _grid_diag.complete()
    _route.finish_geometry()
    file_images = getattr(profile.publish,'file_images',False) is True
    preview = None
    if not file_images:
        preview = png(overlay)
        (job_dir/'rectified.png').write_bytes(base64.b64decode(preview.split(',',1)[1]))
        profile.publish({'preview_ready':True,'rectification':geometry['rectification']})
    geo_s = time.perf_counter() - started
    ocr_start = time.perf_counter()
    geometry['columns'] = columns
    # First band is the table header. All subsequent bands are physical rows.
    # P1: extract each cell once, then submit single-line recognition in batches.
    # Physical row numbers are DERIVED from the ordered grid, not claimed as OCR.
    ocr_mode = setting('OCR_TABLE_MODE', 'cell')
    if ocr_mode not in ('cell','batch'):raise ValueError('OCR_TABLE_MODE: cell или batch')
    profile.phase('Подготовка ячеек таблицы')
    cell_requests, crop_map = [], {}
    # E1: cache original source pixels; the usual remapped crop remains primary.
    original_numeric_cache = OriginalNumericCache(
        image, rect, max_bytes=positive_int('OCR_ORIGINAL_CACHE_MB',32)*1024*1024)
    body_row_count = len(ys)-2
    field_order = ('name','quantity','price') + (('printed_total',) if 'printed_total' in columns else ())
    for idx in range(1, body_row_count+1):
        for field in field_order:
            _crop_t0=time.perf_counter() if debug_perf is not None else None
            crop, offset, source_bbox = cell_crop(rect, idx, columns[field])
            if debug_perf is not None:
                debug_perf.add_crop(field,(time.perf_counter()-_crop_t0)*1000,crop.shape)
            cell_requests.append(BatchCell(crop, idx, field, offset, source_bbox))
            if field == 'name' and hasattr(profile.publish, 'name_crops'):
                profile.publish.name_crops[idx] = crop
            if field in ('quantity','price','printed_total'):
                crop_map[(idx,field)] = crop
    from .ocr.engine import _TEXT_LAST_ROW
    # LIVE_TOTAL_RING_V1
    from .ocr import live_total_ring as _ltr
    from .ocr import live_receipt as _live_receipt
    _ltr_session, _ltr_token = _ltr.activate(profile.publish, body_row_count,
        setting('OCR_LIVE_TOTAL_RING_V1','0') == '1')
    _live_session, _live_token = _live_receipt.activate(profile.publish,
        setting('OCR_LIVE_RECEIPT','1') == '1')
    text_last_token = _TEXT_LAST_ROW.set(body_row_count)
    # Encode independent output artifacts while OCR reads the source pixels.
    from concurrent.futures import ThreadPoolExecutor
    map_path = job_dir/'rectification_map.npz'
    def prepare_files():
        if file_images:
            _save_png(job_dir/'rectified.png',overlay)
            profile.publish({'preview_ready':True,'rectification':geometry['rectification']})
            if reuse_png and image is original_image:
                (job_dir/'original.png').write_bytes(data)
            else:
                _save_png(job_dir/'original.png',image)
        if training_mesh is not None:
            try:
                np.savez(job_dir/'grid_mesh.npz', cells=training_mesh[0], amount=training_mesh[1])
            except OSError:
                import logging
                logging.exception('Could not save training mesh')
        np.savez_compressed(map_path, map_x=rect.map_x, map_y=rect.map_y)
        return None if file_images else png(image)
    file_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix='grid-output')
    original_png = file_pool.submit(prepare_files)
    from contextvars import copy_context
    from functools import partial
    price_context = copy_context()
    price_retries = {}
    price_evidence = {}
    targeted_v5 = None
    # Use the existing output worker once encoding is done. Its caller context
    # selects the original V5 session, not the numeric worker's Tiny session.
    def read_original_price(idx):
        with rec_scope([(idx,'price')], 'uncropped_price'):
            return read_line(crop_map[idx,'price'])
    def schedule_price(idx, text):
        if number(text) is None and idx not in price_retries:
            price_retries[idx] = file_pool.submit(price_context.copy().run, read_original_price, idx)
    try:
        parallel_footer = None
        deferred_total = []
        if ocr_mode == 'cell':
            profile.phase('Поячеечный OCR: итог, названия и цифры параллельно'
                          if setting('OCR_TABLE_PARALLEL', '1') == '1'
                          else 'Поячеечный OCR: итог и таблица параллельно')
            def read_footer_and_candidates():
                footer_start = time.perf_counter()
                bottom = table_source_bottom(rect,xs,ys)
                polygon = rect.info.get('amount_polygon')
                footer_result = None
                if adaptive_enabled and body_row_count<=4 and polygon is not None:
                    footer_result = _short_boxed_total(image,polygon,bottom)
                if footer_result is None:
                    footer_result = read_boxed_total(image,polygon,bottom,deferred=deferred_total)
                if footer_result is None:
                    footer_result = read_printed_footer(image, bottom, footer_guide=footer_focus_guide)
                if footer_result.get('total') is not None and not footer_result.get('tiny_box'):
                    profile.publish({'live_receipt_footer':str(footer_result['total'])})
                footer_result['footer_read_ms'] = round((time.perf_counter()-footer_start)*1000,3)
                if e4_enabled and not adaptive_enabled and setting('OCR_E4_FAST_GATE','1') != '1':
                    candidate_start = time.perf_counter()
                    footer_result['numeric_candidates'] = collect_v5_candidates(crop_map)
                    footer_result['candidate_read_ms'] = round((time.perf_counter()-candidate_start)*1000,3)
                return footer_result
            readouts, batch_stats, parallel_footer = read_parallel(
                cell_requests, read_footer_and_candidates,
                partial(read_cells, on_price=schedule_price,
                        integer_cnn='printed_total' not in columns and rect.info.get('amount_polygon') is not None
                        and setting('OCR_INTEGER_CNN','1') == '1'),
                batch_size=positive_int('OCR_REC_BATCH_NUM',8), ordinal_reader=ordinal_reader)
            if parallel_footer and parallel_footer.get('tiny_box'):
                if not _box_matches_cells(readouts,body_row_count,parallel_footer['total']):
                    from .ocr.engine import inference_lane
                    with inference_lane('footer'):
                        parallel_footer = read_boxed_total(image,rect.info['amount_polygon'],
                            parallel_footer['y_bottom'],deferred=deferred_total)
                if parallel_footer:
                    profile.publish({'live_receipt_footer':str(parallel_footer['total'])})
            targeted_v5 = _verify_integer_reads(cell_requests, readouts, parallel_footer,
                batch_stats, schedule_price, crop_map if adaptive_enabled else None)
            batch_stats['early_price_retries'] = sorted(price_retries)
        else:
            if ordinal_reader:
                profile.phase('Сверка печатной нумерации строк')
                verify_ordinals()
            profile.phase('OCR P1: пакетный RapidOCR')
            table_started = time.perf_counter()
            readouts, batch_stats = read_batches(cell_requests, batch_size=positive_int('OCR_REC_BATCH_NUM',8))
            batch_stats['table_wall_ms'] = round((time.perf_counter()-table_started)*1000,3)
    finally:
        file_pool.shutdown(wait=True)
        _TEXT_LAST_ROW.reset(text_last_token)
        _live_receipt.flush(_live_session)
        _live_receipt.deactivate(_live_token)
        _ltr.deactivate(_ltr_token)
    geometry['ocr_mode'] = ocr_mode
    geometry['ocr_batch'] = batch_stats
    if ocr_mode == 'batch' and debug_perf is not None:
        debug_perf.add_lane('table',batch_stats.get('table_wall_ms'),status='batch')
    log_budget_events(processing_log, batch_stats, 'Первичная подготовка')
    if batch_stats.get('cell_fallback'):
        geometry['warnings'].append('Поячеечный OCR использовал резервный пакетный режим для части ячеек.')
    if batch_stats['batch_fallback']:
        geometry['warnings'].append('Пакетный OCR был частично заменён поячейковым: ' + '; '.join(batch_stats['errors'][:2]))
        processing_log.append({'type':'operation', 'stage':'Пакетный OCR',
                               'message':f"Пакетный OCR заменён поячейковым для {batch_stats['batch_fallback']} ячеек."})
    from .ocr import text_quality_gate as tqg
    text_review_v3 = tqg.enabled()
    profile.phase('OCR P1: сборка товарных строк')
    isolated_quantity = {}
    blank_quantities = [idx for idx in range(1, body_row_count+1)
                        if not str(readouts[(idx,'quantity')].get('text') or '').strip()]
    if len(blank_quantities) > 1:
        from .ocr import engine as _ocr_engine
        _name_count = min(len(_ocr_engine._NAME_LANES),
                          max(1, positive_int('OCR_NAME_LANES', len(_ocr_engine._NAME_LANES))))
        if setting('OCR_SPLIT_ROWS', '1') != '1' or setting('OCR_TABLE_PARALLEL', '1') != '1':
            _name_count = 1
        _isolated_lanes = _ocr_engine._NAME_LANES[:_name_count]
        if len(_isolated_lanes) > 1:
            def read_isolated(idx, lane):
                with _ocr_engine.inference_lane(lane):
                    token = _ocr_engine._NAME_MODEL.set('v5_cyrillic_mobile')
                    try:
                        with rec_scope([(idx,'quantity')], 'isolated_quantity'):
                            return read_isolated_quantity(crop_map[idx,'quantity'])
                    finally:
                        _ocr_engine._NAME_MODEL.reset(token)
            with ThreadPoolExecutor(max_workers=min(len(blank_quantities), len(_isolated_lanes)),
                                    thread_name_prefix='isolated-quantity') as pool:
                futures = {idx: pool.submit(copy_context().run, read_isolated, idx,
                                            _isolated_lanes[pos % len(_isolated_lanes)])
                           for pos, idx in enumerate(blank_quantities)}
                for idx in blank_quantities:
                    isolated_quantity[idx] = futures[idx].result()
    for idx in range(1, body_row_count+1):
        k = columns['number']
        cells = {'number': {
            'text':str(idx), 'confidence':None, 'derived':True,
            'strategy':'physical_row_order', 'cell_id':f'{idx}-number',
            'row_id':idx, 'column_id':'number',
            'bbox':[xs[k],ys[idx],xs[k+1],ys[idx+1]],
            'source_bbox':[], 'blocks':[]}}
        cells.update({field:readouts[(idx,field)] for field in field_order})
        if number(cells['price']['text']) is None:
            future = price_retries.get(idx)
            observed = future.result() if future is not None else read_original_price(idx)
            if observed and observed['confidence']>=.85 and number(observed['text']) is not None:
                price_evidence[idx] = observed['text']
            if observed and observed['confidence']>=.9 and number(observed['text']) is not None:
                cells['price'].update(**observed,strategy='uncropped_price',model_id='v5_cyrillic_mobile')
        if not str(cells['quantity'].get('text') or '').strip():
            if idx in isolated_quantity:
                retry_digit = isolated_quantity[idx]
            else:
                with rec_scope([(idx,'quantity')], 'isolated_quantity'):
                    retry_digit = read_isolated_quantity(crop_map[idx,'quantity'])
            if retry_digit:
                cells['quantity'].update(**retry_digit, strategy='isolated_quantity',
                                         model_id='v5_cyrillic_mobile')
        _grid_final = geometry.get('grid_anomaly_v3',{}).get('final',{})
        _grid_observed = geometry.get('printed_ordinals',{}).get('final',{}).get('observations',{}).get(idx)
        if _grid_observed is None:
            _grid_observed = _grid_final.get('number_check',{}).get('observations',{}).get(idx)
        if _grid_observed is not None:
            cells['number']['printed_observation'] = _grid_observed
        if text_review_v3:
            if idx == body_row_count:
                decision = tqg.plan(cells, rows, number, setting('OCR_VAT_RATE_PERCENT','16'))
                cells['name']['vat_gate'] = decision
                if decision == 'verify':
                    candidate = next(c for c in cell_requests if c.row_id == idx and c.column_id == 'name')
                    try:
                        with rec_scope([(idx,'name')], 'vat_name_gate_retry'):
                            alternate = tqg.verify(candidate, cells['name'], read_cell, read_full)
                    except Exception as exc:
                        _grid_diag.caught(locals(), 'App/pipeline.py:_process_route_body:L691')
                        alternate = None
                        processing_log.append({'type':'error','stage':'VAT gate','message':str(exc)})
                    if alternate and tqg.vat_marker(alternate['text']):
                        alternate['source_bbox'] = candidate.source_bbox
                        alternate['vat_gate'] = 'verified_marker'
                        cells['name'] = alternate
                    else:
                        cells['name']['vat_name_review'] = True
                elif decision == 'uncertain_no_retry':
                    cells['name']['vat_name_review'] = True
        else:
            if idx == body_row_count and not _vat_marker_strict(cells['name']['text']):
                # VAT name may be split across several observed printed fragments.
                old = cells['name']
                candidate = next(c for c in cell_requests if c.row_id == idx and c.column_id == 'name')
                with rec_scope([(idx,'name')], 'vat_name_retry'):
                    alternate = read_cell(candidate.image, idx, 'name', candidate.offset, force_single=True)
                if _vat_marker_strict(alternate['text']):
                    alternate['source_bbox'] = candidate.source_bbox
                    cells['name'] = alternate
        from .train.memory import restore_name
        restore_name(cells['name'], cell_requests[(idx-1)*len(field_order)].image)
        name_text = cells['name']['text'].strip()
        if name_text and cells['name']['confidence'] < .5:
            geometry['warnings'].append(f'Строка {idx}: низкая уверенность в наименовании, проверьте текст.')
        if not name_text and not cells['quantity']['text'] and not cells['price']['text']:
            geometry['warnings'].append(f'Строка {idx} не распознана: проверьте сетку.')
        vat = bool(_vat_marker_strict(name_text))
        if vat: cells['number']['text'] = ''  # Tax line is not a product ordinal.
        q,p = number(cells['quantity']['text']),number(cells['price']['text'])
        printed = number(cells['printed_total']['text']) if 'printed_total' in cells else None
        rows.append({'row_id':idx,'kind':'tax' if vat else 'product','cells':cells,
                     'line_total':str(q*p) if q is not None and p is not None else None,
                     'printed_line_total':str(printed) if printed is not None else None,
                     'printed_line_match':(abs(q*p-printed) <= Decimal('0.01')) if
                         q is not None and p is not None and printed is not None else None})
    # Snapshot pre-retry observations, including OCR scores for provenance.
    primary_numeric_observations = {
        CandidateBook.key(row['row_id'], field): {
            'text': row['cells'][field]['text'],
            'confidence': row['cells'][field].get('confidence'),
            'model_id':row['cells'][field].get('model_id','v5_cyrillic_mobile')}
        for row in rows for field in ('quantity','price','printed_total')
        if field in row['cells']
    }
    _ltr.sync(_ltr_session, rows)
    profile.phase('OCR P1: выборочное восстановление чисел')
    retry_budget = positive_int('OCR_P1_MAX_RETRIES', 4)
    initial_recovery = ({'attempted':0,'changed':[],'candidates':[],
                         'details':[],'delegated':'e4_independent_original_roi'}
                        if e4_enabled and setting('OCR_E4_ROUTE_RETRIES','1') == '1' else
                        recover_invalid_and_rows(rows,crop_map,max_retries=retry_budget))
    geometry['ocr_recovery'] = {'initial':initial_recovery}
    log_retry_details(processing_log, initial_recovery, 'Первичная проверка чисел')
    recovered_tax_bottom = None
    if not any(row['kind'] == 'tax' for row in rows):
        profile.phase('Проверка строки НДС под сеткой')
        recovered_tax = recover_tax_below_grid(image, rect, columns, len(rows)+1)
        if recovered_tax:
            row, recovered_tax_bottom, footer_marker, tax_crops = recovered_tax
            rows.append(row)
            for field, crop in tax_crops.items():
                cell = row['cells'][field]
                cell_requests.append(BatchCell(crop, row['row_id'], field,
                                               tuple(cell['bbox'][:2]), cell['source_bbox']))
                crop_map[(row['row_id'],field)] = crop
                # VAT outside the mesh is already an original-pixel extraction.
            processing_log.append({'type':'operation', 'stage':'Проверка НДС',
                                   'message':'Строка НДС найдена под границей сетки.'})
            geometry['footer_marker'] = footer_marker
            geometry['warnings'].append('Строка НДС прочитана под границей сетки; проверьте её расположение и данные.')
            # Show the independently read band below the existing mesh in a
            # different color; do not draw it as a detected physical grid line.
            left, top = rect.info['source_offset']
            right = min(image.shape[1], left + overlay.shape[1])
            bottom = min(image.shape[0], max(top + overlay.shape[0], recovered_tax_bottom + 16))
            expanded = image[top:bottom, left:right].copy()
            expanded[:overlay.shape[0], :overlay.shape[1]] = overlay
            for field in ('name', 'quantity', 'price'):
                points = np.rint(np.asarray(row['cells'][field]['source_bbox']) - [left, top]).astype(np.int32)
                cv2.polylines(expanded, [points], True, (0, 160, 255), 2, cv2.LINE_AA)
            overlay = expanded
            preview = png(overlay)
            (job_dir/'rectified.png').write_bytes(base64.b64decode(preview.split(',',1)[1]))
    # The printed total is below the table, outside the mesh; use the inverse
    # map to locate that region in the original, then OCR it independently.
    y_bottom = table_source_bottom(rect, xs, ys)
    if recovered_tax_bottom is not None:
        y_bottom = max(y_bottom, recovered_tax_bottom)
    if parallel_footer and parallel_footer.get('boxed'):
        # Confirm an independent OCR observation against the complete line sum.
        if _prices_support_footer(rows, price_evidence, parallel_footer):
            parallel_footer['attempts'][0]['supported_by_price_reads'] = True
        elif not _confirm_boxed_total(parallel_footer, rows, deferred_total):
            parallel_footer = None
    if parallel_footer is None or parallel_footer['y_bottom'] != y_bottom:
        footer_result = read_printed_footer(image, y_bottom, rows, footer_guide=footer_focus_guide)
    else:
        footer_result = parallel_footer
    total, footer_lines, footer_attempts = (footer_result['total'],
        footer_result['lines'], footer_result['attempts'])
    # Only investigate footer mismatch AFTER normal OCR; never invent numbers.
    _ltr.sync(_ltr_session, rows)
    profile.phase('OCR P1: проверка напечатанного итога')
    expected_total = number(total)
    missing_total = expected_total is None
    incomplete_before = any(row['line_total'] is None for row in rows)
    before_sum = sum((Decimal(row['line_total']) for row in rows if row['line_total'] is not None), Decimal(0))
    receipt_mismatch = expected_total is not None and (incomplete_before or abs(before_sum-expected_total) > Decimal('0.01'))
    row_mismatch = any(row.get('printed_line_match') is False for row in rows)
    taxes_before = [row for row in rows if row['kind'] == 'tax']
    vat_rate = Decimal(setting('OCR_VAT_RATE_PERCENT', '16'))
    products_before = sum((Decimal(row['line_total']) for row in rows
                           if row['kind'] == 'product' and row['line_total'] is not None), Decimal(0))
    tax_before = sum((Decimal(row['line_total']) for row in taxes_before if row['line_total'] is not None), Decimal(0))
    vat_mismatch = bool(taxes_before and not incomplete_before and
                        abs(tax_before-products_before*vat_rate/100) > Decimal('1'))
    budget_limited = bool(batch_stats.get('numeric_roi_crop_exceeded') or
                          batch_stats.get('numeric_roi_budget_exceeded') or
                          batch_stats.get('numeric_roi_skipped_cells') or
                          batch_stats.get('numeric_roi_currency_skipped_cells'))
    low_confidence = any(float(row['cells'][field].get('confidence') or 0) < .80
                         for row in rows for field in ('quantity', 'price'))
    retry_required = incomplete_before or receipt_mismatch or row_mismatch or missing_total
    expanded_recovery = {'attempted':0, 'details':[], 'changed':[], 'candidates':[], 'batch':None}
    if retry_required and (not e4_enabled or setting('OCR_E4_ROUTE_RETRIES','1') != '1'):
        processing_log.append({'type':'check', 'stage':'Контроль сумм',
                               'printed_total':str(expected_total) if expected_total is not None else None,
                               'computed_total':str(before_sum), 'incomplete':incomplete_before,
                               'receipt_mismatch':receipt_mismatch, 'row_mismatch':row_mismatch,
                               'vat_mismatch':vat_mismatch, 'missing_total':missing_total,
                               'budget_limited':budget_limited, 'low_confidence':low_confidence,
                               'message':f'Контроль сумм: напечатано {total if total is not None else "не распознано"}, рассчитано {before_sum}; '
                                         f'неполных строк: {sum(row["line_total"] is None for row in rows)}; '
                                         f'НДС {"не совпадает" if vat_mismatch else "проверен или недоступен"}; '
                                         f'итоги строк {"не совпадают" if row_mismatch else "без выявленных расхождений"}; '
                                         f'{"есть числа с низкой уверенностью после исчерпания бюджета" if budget_limited and low_confidence else "проверка чисел завершена"}.'})
        profile.phase('OCR P1: повтор проблемных ячеек с удвоенным бюджетом')
        try:
            expanded_recovery = retry_suspect_cells(
                rows, cell_requests, batch_stats, expected_total, vat_rate,
                batch_size=positive_int('OCR_REC_BATCH_NUM',8))
            processing_log.append({'type':'operation', 'stage':'Повтор с удвоенным бюджетом',
                                   'attempted':expanded_recovery['attempted'],
                                   'message':f"Повтор с удвоенным бюджетом: проверено ячеек "
                                             f"{expanded_recovery['attempted']}; бюджет 24 + 8 мс."})
            if expanded_recovery['batch'] and not expanded_recovery['batch']['numeric_roi_enabled']:
                processing_log.append({'type':'warning', 'stage':'Повтор с удвоенным бюджетом',
                                       'message':'Подготовка числовых ячеек отключена настройкой OCR_NUMERIC_ROI.'})
            log_budget_events(processing_log, expanded_recovery['batch'], 'Повтор с удвоенным бюджетом')
            log_retry_details(processing_log, expanded_recovery, 'Повтор с удвоенным бюджетом')
        except Exception as exc:
            _grid_diag.caught(locals(), 'App/pipeline.py:_process_route_body:L831')
            processing_log.append({'type':'error', 'stage':'Повтор с удвоенным бюджетом',
                                   'message':f'Повтор не выполнен: {type(exc).__name__}: {exc}'})
        profile.phase('OCR P1: дополнительная проверка итога')
    geometry['ocr_recovery']['double_budget'] = expanded_recovery
    footer_recovery = ({'attempted':0,'changed':[],'candidates':[],
                        'details':[],'delegated':'e4_independent_original_roi'}
                       if e4_enabled and setting('OCR_E4_ROUTE_RETRIES','1') == '1' else
                       recover_total_mismatch(rows,crop_map,number(total),
                           max_retries=max(0,retry_budget-initial_recovery['attempted'])))
    geometry['ocr_recovery']['footer'] = footer_recovery
    log_retry_details(processing_log, footer_recovery, 'Дополнительная проверка итога')
    _ltr.sync(_ltr_session, rows)
    thermal_keys = set()
    if training_mesh is not None and columns.get('price') == 3 and 'printed_total' not in columns:
        for row in rows:
            cell = row['cells'].get('price', {})
            value = number(cell.get('text'))
            if not cell.get('user_verified') and (
                    value is None or not value.is_finite() or value != value.to_integral_value()):
                thermal_keys.add((row['row_id'], 'price'))
    if thermal_keys:
        profile.phase('Thermal CNN: проверка цен при дефекте печати')
        try:
            from .ocr.thermal_digits import recover_prices
            thermal = recover_prices(image, training_mesh[0], crop_map, rows, thermal_keys,
                                     total, footer_attempts, vat_rate)
        except Exception as exc:
            thermal = {'status':'error', 'error':str(exc)}
        geometry['thermal_cnn'] = thermal
        if thermal['status'] == 'accepted':
            _ltr.sync(_ltr_session, rows)
            processing_log.append({'type':'operation', 'stage':'Thermal CNN',
                'message':f'Цены подтверждены арифметикой, ячеек — {len(thermal_keys)}.'})
        else:
            thermal_keys.clear()
    fractional_price_keys = []
    for row in rows:
        cell = row.get('cells', {}).get('price', {})
        value = number(cell.get('text'))
        if (value is not None and value.is_finite() and value != value.to_integral_value()
                and not cell.get('user_verified')):
            fractional_price_keys.append((row['row_id'], 'price'))
            processing_log.append({'type':'check', 'stage':'Проверка дробной цены',
                'row_id':row['row_id'], 'column_id':'price', 'text':cell.get('text'),
                'message':f'Строка {row["row_id"]}: цена «{cell.get("text")}» дробная; '
                          'ожидается целое число, выполняется повторное распознавание.'})
    if fractional_price_keys:
        geometry['fractional_price_check'] = {'rows':[key[0] for key in fractional_price_keys]}
    # Read only problematic numeric cells first. E4 reuses these exact observations.
    first_v5 = (parallel_footer or {}).get('numeric_candidates') or targeted_v5
    confirmed_v5 = set()
    if e4_enabled:
        targets = [(r['row_id'], field) for r in rows for field in ('quantity','price','printed_total')
                   if (r['row_id'], field) in crop_map and (r['row_id'], field) not in thermal_keys
                   and not r['cells'][field].get('user_verified')
                   and (parse_number(r['cells'][field].get('text')) is None or
                        (r['kind']=='product' and field=='quantity' and
                         parse_number(r['cells'][field].get('text')) == 0))][:10]
        if targets or fractional_price_keys:
            profile.phase('V5: проверка проблемных цифр')
            if first_v5 is None:
                first_v5 = collect_v5_candidates({k:crop_map[k] for k in targets + fractional_price_keys})
            elif targeted_v5:
                remaining = {k:crop_map[k] for k in targets + fractional_price_keys
                             if k not in first_v5['attempted']}
                if remaining:
                    extra = collect_v5_candidates(remaining)
                    first_v5['attempted'].update(extra['attempted'])
                    for group in ('observations','errors'):
                        first_v5[group].extend(extra[group])
            confirmed_v5 = _confirmed_v5(rows, first_v5, targets + fractional_price_keys,
                                         total, footer_attempts, vat_rate)
            geometry['v5_first'] = dict(checked=targets + fractional_price_keys,
                                        confirmed=sorted(confirmed_v5))
    def numeric_candidates(crops):
        if not first_v5:
            return collect_v5_candidates(crops)
        fresh = collect_v5_candidates({k:v for k,v in crops.items() if k not in first_v5['attempted']})
        fresh['attempted'].update(first_v5['attempted'].intersection(crops))
        for group in ('observations', 'errors'):
            fresh[group].extend(o for o in first_v5[group] if (o['row_id'],o['field']) in crops)
        return fresh

    profile.phase('E5: проверка проблемных цифр Tesseract')
    try:
        fractional_e5 = (recover_with_tesseract(
            rows, crop_map, {}, accept_invalid=False, force_keys=fractional_price_keys,
            exclude_keys=confirmed_v5,
            integer_price_keys=fractional_price_keys, max_cells=len(fractional_price_keys))
            if fractional_price_keys else {'status':'not_needed','details':[],'candidates':[]})
        # E5_TESSERACT_SEQUENTIAL_V1: independently observed total, not computed total.
        e5_result = recover_with_tesseract(rows, crop_map, geometry['ocr_recovery'],
            printed_total=total, footer_attempts=footer_attempts, vat_rate=vat_rate,
            exclude_keys=thermal_keys.union(fractional_price_keys, confirmed_v5))
        e5_result['details'] = fractional_e5['details'] + e5_result['details']
        e5_result['candidates'] = fractional_e5['candidates'] + e5_result['candidates']
        if fractional_e5['status'] in ('error', 'unavailable'):
            e5_result['status'] = fractional_e5['status']
            e5_result['error'] = fractional_e5.get('error')
        elif fractional_e5['details'] and e5_result['status'] == 'not_needed':
            e5_result['status'] = 'completed'
    except Exception as exc:
        _grid_diag.caught(locals(), 'App/pipeline.py:_process_route_body:L848')
        e5_result = {'status':'error', 'details':[], 'candidates':[],
                     'error':f'{type(exc).__name__}: {exc}'}
    geometry['e5_tesseract'] = e5_result
    if e5_result['status'] in ('error', 'unavailable'):
        geometry['warnings'].append('Резервный Tesseract для проблемных цифр недоступен; проверьте результат.')
    for detail in e5_result['details']:
        observations = ', '.join(a['text'] or 'нет результата' for a in detail['attempts'])
        processing_log.append({'type':'retry', 'stage':'E5 Tesseract KAZ', **detail,
            'message':f"Строка {detail['row_id']}, {detail['column_id']}: Tesseract прочитал {observations}; "
                      f"{'принято' if detail['accepted'] else 'сохранено для проверки'}."})
    if e5_result['status'] in ('error', 'unavailable'):
        processing_log.append({'type':'warning', 'stage':'E5 Tesseract KAZ',
                               'message':f"Резервное чтение недоступно: {e5_result.get('error')}"})
    # E1: finish the normal OCR pipeline first.  Do not mutate its numbers;
    # independent source-pixel observations form alternatives for a bounded
    # candidate matrix, not automatic replacements.
    if e4_enabled:profile.phase('Сверка матрицы чисел')
    e5_book = CandidateBook()
    for candidate in e5_result['candidates']:
        e5_book.add(candidate['row_id'], candidate['field'], candidate['text'], None,
                    'e5_'+candidate['variant'], model='tesseract_kaz')
    numeric_book_export = e5_book.export()
    numeric_matrix = {'status':'not_run' if e4_enabled else 'disabled', 'review_required':e4_enabled}
    original_roi_experiment = {}
    numeric_auto_corrections = {'status':'not_run','changes':[]}
    footer_variant_attempts = []
    vat_evidence = {'source': None, 'source_status': 'not_run', 'observations': []}
    printed_vat_observed = None
    if e4_enabled:
        try:
            audit_sum = sum((Decimal(r['line_total']) for r in rows if r['line_total'] is not None), Decimal(0))
            book = CandidateBook.from_receipt(rows, primary_numeric_observations,
                                             geometry['ocr_recovery'], total, footer_attempts)
            for candidate in e5_result['candidates']:
                book.add(candidate['row_id'], candidate['field'], candidate['text'], None,
                         'e5_'+candidate['variant'], model='tesseract_kaz')
            # MULTILINE_VAT_FAST_E4_V1: cheap proof of internal consistency first.
            # Arithmetic is never used to CREATE OCR candidates.
            gate = primary_consistency(rows, total, footer_attempts,
                min_cell_conf=float(setting('OCR_E4_GATE_MIN_CELL_CONF','0.75')),
                min_footer_conf=float(setting('OCR_E4_GATE_MIN_FOOTER_CONF','0.86')))
            fast_matrix = None
            skip_secondary = False
            if gate['eligible'] and not fractional_price_keys and setting('OCR_E4_FAST_GATE','1') == '1':
                seed_printed_vat(rows, book)
                fast_matrix = solve_matrix(rows, book, vat_rate,
                    max_nodes=positive_int('OCR_MATRIX_MAX_NODES',100000))
                skip_secondary = (fast_matrix['status']=='unique_math_match' and
                                  not fast_matrix.get('review_required') and
                                  not fast_matrix.get('search_truncated') and
                                  not fast_matrix.get('recommended_changes'))
            geometry['e4_fast_gate'] = {
                **gate, 'enabled':setting('OCR_E4_FAST_GATE','1') == '1',
                'skipped_independent_v5':skip_secondary,
                'primary_matrix_status':fast_matrix.get('status') if fast_matrix else None}
            if skip_secondary:
                processing_log.append({'type':'operation','stage':'E4 быстрый контроль',
                    'message':'Основные OCR-цифры, наблюдаемый итог и матрица согласованы; '
                              'дополнительный полный V5 не запускался.'})
                if adaptive_enabled:
                    # Keep the existing early-preview contract when fast checks
                    # resolve the matrix before adaptive V5 sampling.
                    elapsed = (time.perf_counter()-profile.start_wall)*1000
                    snapshot = make_early_snapshot(rows, book, fast_matrix, total,
                                                  vat_rate, elapsed, 0, job_dir.name)
                    temp = job_dir/'e4_early_result.json.tmp'
                    temp.write_text(json.dumps(snapshot,ensure_ascii=False,indent=2),encoding='utf-8')
                    temp.replace(job_dir/'e4_early_result.json')
                    adaptive_info.update(first_ready=True, first_elapsed_ms=round(elapsed,2),
                                         probes_before_first=0, probes_used=0,
                                         early_solver_checks=1,
                                         first_matrix_status='unique_math_match',
                                         adaptive_collect_ms=0)
                    profile.publish({'e4_early_ready':True,'e4_first_result':snapshot,
                                     'e4_background_verification':'running'})
            collected = None
            early_scan = None
            if adaptive_enabled and not skip_secondary:
                profile.phase('E4: поиск первого предварительного результата')
                def publish_first_matrix(matrix, candidate_book, scans):
                    # This is a read-only, immutable snapshot, separate from receipt.json.
                    elapsed = (time.perf_counter()-profile.start_wall)*1000
                    snapshot = make_early_snapshot(rows, candidate_book, matrix, total,
                                                  vat_rate, elapsed, scans, job_dir.name)
                    temp = job_dir/'e4_early_result.json.tmp'
                    temp.write_text(json.dumps(snapshot,ensure_ascii=False,indent=2),encoding='utf-8')
                    temp.replace(job_dir/'e4_early_result.json')
                    adaptive_info.update(first_ready=True, first_elapsed_ms=round(
                        (time.perf_counter()-profile.start_wall)*1000,2), probes_before_first=scans)
                    profile.publish({'e4_early_ready':True, 'e4_first_result':snapshot,
                                     'e4_background_verification':'running'})
                    processing_log.append({'type':'operation','stage':'E4 предварительный результат',
                        'message':f'Первый согласованный снимок сохранён через {adaptive_info["first_elapsed_ms"]:.0f} мс; полная проверка продолжается.'})
                try:
                    probe_limit = positive_int('OCR_E4_TARGETED_MAX_PROBES',max(4,len(targets)))
                    suspicious = prioritize_suspects(rows, crop_map,limit=probe_limit)
                    early_scan = adaptive_collect(rows, book, crop_map, vat_rate,
                        numeric_candidates, publish_first_matrix,
                        max_nodes=positive_int('OCR_E4_ADAPTIVE_MAX_NODES',2500),
                        priority_keys=list(dict.fromkeys(sorted(confirmed_v5) + targets + suspicious)),
                        max_probes=(probe_limit
                                    if setting('OCR_E4_TARGETED_FIRST','1')=='1'
                                    else None))
                    collected = early_scan['collected']
                    adaptive_info.update(probes_used=early_scan['probes_used'],
                        early_solver_checks=early_scan['matrix_checks'],
                        first_matrix_status=early_scan['last_matrix_status'],
                        adaptive_collect_ms=early_scan['elapsed_ms'])
                except Exception as exc:
                    _grid_diag.caught(locals(), 'App/pipeline.py:_process_route_body:L954')
                    adaptive_info['error'] = f'{type(exc).__name__}: {exc}'
                    report_issue(source='E4_adaptive',operation='early_collect',
                                 kind='early_exception',error=exc,fallback='full_e4')
                # Early ranking/VAT evidence must not reorder or restrict the
                # normal final audit. Rebuild it with the baseline provenance.
                book = CandidateBook.from_receipt(rows, primary_numeric_observations,
                                                 geometry['ocr_recovery'], total, footer_attempts)
                profile.phase('E4: полная проверка чисел')
                # Build the FINAL book in the baseline insertion order. Early
                # ranking must not change confidence ties or candidate caps.
                book = CandidateBook.from_receipt(rows, primary_numeric_observations,
                                                 geometry['ocr_recovery'], total, footer_attempts)
                profile.phase('E4: полная проверка после предварительного результата')
            else:
                collected = ({'observations':[], 'errors':[], 'attempted':set()}
                             if skip_secondary else (parallel_footer or {}).get('numeric_candidates'))
            if collected is None:
                collected = numeric_candidates(crop_map)
            # A full independent sweep is a fallback, not the normal path.
            # Stop after E4 found an eligible unique first result; remaining
            # cells are not silently labelled as having been OCR-checked.
            targeted_resolved = bool(early_scan and early_scan.get('early_found') and
                                     setting('OCR_E4_TARGETED_FIRST','1')=='1')
            geometry['e4_fast_gate']['targeted_resolved'] = targeted_resolved
            missing = ({} if skip_secondary or targeted_resolved else
                       {key:crop for key,crop in crop_map.items()
                        if key not in collected['attempted']})
            if missing:
                extra = numeric_candidates(missing)
                collected['observations'].extend(extra['observations'])
                collected['errors'].extend(extra['errors'])
                collected['attempted'].update(extra['attempted'])
            if adaptive_enabled:
                # Some attempts may be intentionally omitted on an eligible
                # unique partial solution; numbers reflect ACTUAL calls.
                # Never rescan price/currency variants already observed.
                order = {key:i for i,key in enumerate(crop_map)}
                collected['observations'].sort(key=lambda o:order[(o['row_id'],o['field'])])
                adaptive_info['full_v5_cells'] = len(collected['attempted'])
            candidate_calls = len(collected['attempted'])
            candidate_failures = collected['errors']
            for candidate in collected['observations']:
                book.add(candidate['row_id'],candidate['field'],candidate['text'],
                         candidate['confidence'],candidate.get('path','v5_numeric_candidate'),
                         model=candidate.get('model_id','v5_cyrillic_mobile'))
            if candidate_failures:
                geometry['warnings'].append('Не удалось собрать все резервные OCR-варианты чисел; проверьте результат.')
            for candidate in e5_result['candidates']:
                book.add(candidate['row_id'], candidate['field'], candidate['text'], None,
                         'e5_'+candidate['variant'], model='tesseract_kaz')
            seed = seed_printed_vat(rows, book)
            vat_evidence = {'source':seed['source'], 'source_status':seed['status'],
                            'observations':[], 'probes':0, 'errors':[]}
            printed_vat_observed = (observed_vat_text(book, preferred=seed.get('text'))
                                    or printed_vat_observed)
            numeric_matrix = solve_matrix(rows, book, vat_rate,
                max_nodes=positive_int('OCR_MATRIX_MAX_NODES',100000))
            initial_matrix_status = numeric_matrix['status']
            # E4_MATH_TARGET_EXPERIMENT_V1: bounded, read-only location prediction.
            # Inferred numbers NEVER enter CandidateBook as observations.
            fast_e5 = {'status':'not_needed', 'details':[], 'candidates':[]}
            fast_targets = []
            if (setting('OCR_E4_FAST_MATH_E5','1') == '1' and
                    numeric_matrix['status'] not in ('unique_math_match', 'ambiguous') and
                    not numeric_matrix.get('search_truncated')):
                fast_targets = select_math_targets(
                    rows, total, book,
                    max_cells=positive_int('OCR_E4_FAST_MATH_E5_MAX_CELLS',2))
                _e5_already_seen = {(d['row_id'], d['column_id']) for d in e5_result['details']}
                fast_targets = [x for x in fast_targets if (x['row_id'], x['field']) not in _e5_already_seen]
                if fast_targets:
                    profile.phase('E4 FAST: адресная проверка Tesseract KAZ')
                    _fast_e5_started = time.perf_counter()
                    try:
                        fast_e5 = recover_with_tesseract(
                            rows, crop_map, {}, accept_invalid=False,
                            force_keys=[(x['row_id'],x['field']) for x in fast_targets],
                            max_cells=len(fast_targets))
                    except Exception as exc:
                        _grid_diag.caught(locals(), 'App/pipeline.py:_process_route_body:L1033')
                        fast_e5 = {'status':'error', 'details':[], 'candidates':[],
                                   'error':f'{type(exc).__name__}: {exc}'}
                    fast_e5['wall_ms'] = round((time.perf_counter()-_fast_e5_started)*1000,3)
                    for candidate in fast_e5.get('candidates', []):
                        book.add(candidate['row_id'],candidate['field'],candidate['text'],None,
                                 'e5_math_target_'+candidate['variant'],model='tesseract_kaz')
                    if fast_e5.get('candidates'):
                        numeric_matrix = solve_matrix(
                            rows, book, vat_rate,
                            max_nodes=positive_int('OCR_MATRIX_MAX_NODES',100000))
                    processing_log.append({'type':'operation',
                        'stage':'E4 FAST адресная E5',
                        'message':'Адресная E5: '
                            +str([(x['row_id'],x['field']) for x in fast_targets])
                            +'; результат '+str(numeric_matrix['status']),
                        'targets':fast_targets, 'e5_status':fast_e5.get('status'),
                        'elapsed_ms':fast_e5.get('wall_ms'),
                        'matrix_before':initial_matrix_status,
                        'matrix_after':numeric_matrix['status']})
            geometry['e4_math_target'] = {
                'enabled':setting('OCR_E4_FAST_MATH_E5','1') == '1',
                'targets':fast_targets,'e5_status':fast_e5.get('status'),
                'elapsed_ms':fast_e5.get('wall_ms',0),
                'matrix_before':initial_matrix_status,
                'matrix_after':numeric_matrix['status']}
            geometry['e5_tesseract']['early_math_target'] = fast_e5
            original_roi_experiment = {'cache_cells':0,'cache_bytes':0,'rec_calls':0,
                                       'skipped':'matrix_resolved'}
            model_pool = ExperimentModelPool()
            if numeric_matrix['status'] not in ('unique_math_match','ambiguous') or numeric_matrix.get('search_truncated'):
                profile.phase('Резервная проверка оригинальных пикселей')
                for row in rows:
                    for field in ('quantity','price','printed_total'):
                        key=(row['row_id'],field)
                        if key not in crop_map:continue
                        if row['row_id'] <= body_row_count:
                            original_numeric_cache.store(row['row_id'],field,columns[field])
                        else:
                            crop=crop_map[key]
                            if original_numeric_cache.bytes+crop.nbytes<=original_numeric_cache.max_bytes:
                                original_numeric_cache.crops[key]=crop.copy()
                                original_numeric_cache.bytes+=crop.nbytes
                def confirm_footer_pair(attempts):
                    from copy import deepcopy
                    from .ocr.e4_adaptive_early import eligible_first_result
                    probe = deepcopy(book)
                    for attempt in attempts:
                        probe.add_footer(attempt['total'], attempt['confidence'],
                                         attempt['strategy'], model=attempt['model'])
                    trial = solve_matrix(rows, probe, vat_rate,
                        max_nodes=positive_int('OCR_E4_ADAPTIVE_MAX_NODES',2500))
                    return eligible_first_result(trial, rows, probe)

                footer_variant_attempts = scan_footer(
                    image, y_bottom, total, audit_sum,
                    confirm_total=confirm_footer_pair,
                    read_line=read_line, read_full=read_full,
                    # A confident source OCR footer equal to the primary
                    # mathematical total needs no further duplicate OCR.
                    always_check=(setting('OCR_FOOTER_VERIFY_ALWAYS', '1') == '1'
                                  and not (setting('OCR_E4_SKIP_VERIFIED_FOOTER','1') == '1'
                                           and gate['footer_trusted']
                                           and 'total_mismatch' not in gate['reasons'])),
                    max_probes=positive_int('OCR_FOOTER_MAX_PROBES',8),
                    model_pool=model_pool)
                for alternative in footer_variant_attempts:
                    if alternative.get('total') is not None:
                        book.add_footer(alternative['total'], alternative.get('confidence'),
                                        alternative['strategy'],
                                        model=alternative.get('model_id') or alternative.get('model','PP-OCRv5 Cyrillic Mobile / RapidOCR 3.x'))
                # E3: photograph-based OCR of VAT, with its own independent observations.
                # Never infer 'printed VAT' solely by applying the tax percentage.
                vat_evidence = scan_printed_vat(
                    rows, original_numeric_cache, book, vat_rate, read_line=read_line,
                    model_pool=model_pool,
                    always_check=setting('OCR_VAT_VERIFY_ALWAYS','1') == '1',
                    max_probes=positive_int('OCR_VAT_MAX_PROBES',6))
                printed_vat_observed = (observed_vat_text(book, preferred=printed_vat_observed)
                                        or printed_vat_observed)
                original_roi_experiment = original_numeric_cache.run_suspects(
                    rows, book, printed_total=total,
                    max_calls=positive_int('OCR_ORIGINAL_MAX_RECOGNITIONS',8),
                    read_line=read_line, model_pool=model_pool)
                numeric_matrix = solve_matrix(rows, book, vat_rate,
                    max_nodes=positive_int('OCR_MATRIX_MAX_NODES',100000))
                if ((numeric_matrix['status'] != 'unique_math_match' or
                     numeric_matrix.get('review_required') or numeric_matrix.get('recommended_changes')) and
                        setting('OCR_E4_SECOND_PASS','1') == '1'):
                    target_keys={(v['row_id'],v['field']) for v in numeric_matrix.get('recommended_changes',[])}
                    second_pass = original_numeric_cache.escalate_suspects(
                        book, original_roi_experiment, model_pool,
                        max_calls=positive_int('OCR_E4_SECOND_PASS_MAX',3),
                        only_keys=target_keys if numeric_matrix['status']=='unique_math_match' and target_keys else None)
                    original_roi_experiment['second_pass'] = second_pass
                    if second_pass['recognitions']:
                        numeric_matrix = solve_matrix(rows, book, vat_rate,
                            max_nodes=positive_int('OCR_MATRIX_MAX_NODES',100000))
            # E4 may only now have observed letters/symbols in a numeric cell.
            # Give those cells the remaining E5 budget before the final solve.
            e5_seen = {(d['row_id'], d['column_id']) for d in e5_result['details']}
            e5_seen.update((d['row_id'],d['column_id']) for d in fast_e5.get('details',[]))
            # Earlier OCR punctuation can remain in the candidate book after
            # Thermal CNN, templates and receipt arithmetic validated the repair.
            excluded = e5_seen.copy()
            if numeric_matrix['status'] == 'unique_math_match':
                excluded.update(confirmed_v5)
                if not numeric_matrix.get('review_required') and not numeric_matrix.get('recommended_changes'):
                    excluded.update(thermal_keys)
            try:
                late_e5 = recover_with_tesseract(
                    rows, crop_map, {}, book=book, exclude_keys=excluded,
                    max_cells=max(0, 3-len(e5_seen)), accept_invalid=False)
            except Exception as exc:
                _grid_diag.caught(locals(), 'App/pipeline.py:_process_route_body:L1127')
                late_e5 = {'status':'error', 'details':[], 'candidates':[],
                           'error':f'{type(exc).__name__}: {exc}'}
            geometry['e5_tesseract']['after_e4'] = late_e5
            if late_e5['status'] == 'completed':
                e5_result['status'] = 'completed'
            if late_e5['status'] == 'budget_exhausted':
                geometry['warnings'].append('Не все числовые ячейки с символами проверены Tesseract: исчерпан лимит.')
                processing_log.append({'type':'warning', 'stage':'E5 Tesseract KAZ после E4',
                    'message':'Не все числовые ячейки с символами проверены: исчерпан лимит Tesseract.'})
            for detail in late_e5['details']:
                observations = ', '.join(a['text'] or 'нет результата' for a in detail['attempts'])
                processing_log.append({'type':'retry', 'stage':'E5 Tesseract KAZ после E4', **detail,
                    'message':f"Строка {detail['row_id']}, {detail['column_id']}: Tesseract прочитал {observations}; варианты переданы в матрицу."})
            if late_e5['status'] in ('error', 'unavailable'):
                geometry['warnings'].append('Tesseract недоступен для дополнительной проверки цифр после E4.')
                processing_log.append({'type':'warning', 'stage':'E5 Tesseract KAZ после E4',
                    'message':f"Резервное чтение недоступно: {late_e5.get('error')}"})
            for candidate in late_e5['candidates']:
                book.add(candidate['row_id'], candidate['field'], candidate['text'], None,
                         'e5_'+candidate['variant'], model='tesseract_kaz')
            if late_e5['candidates']:
                numeric_matrix = solve_matrix(rows, book, vat_rate,
                    max_nodes=positive_int('OCR_MATRIX_MAX_NODES',100000))
            # Display only a VAT figure that was actually observed by OCR.
            if numeric_matrix.get('status') == 'unique_math_match' and numeric_matrix.get('solutions'):
                printed_vat_observed = (observed_vat_text(
                    book, preferred=numeric_matrix['solutions'][0].get('vat_printed'))
                    or printed_vat_observed)
            # PARTIAL_DIGIT_MATRIX_TRIAL_V1: shadow only, no changes to ordinary E4.
            if (setting('OCR_PARTIAL_DIGIT_TRIAL','1') == '1' and
                    (numeric_matrix.get('status') in ('no_solution','insufficient_candidates') or
                     (fractional_price_keys and (numeric_matrix.get('status') == 'ambiguous' or
                                                  numeric_matrix.get('search_truncated'))))):
                try:
                    from .ocr.partial_digit_lab.partial_digit_trial import trial as _partial_trial, METHODS, EXTENDED
                    _partial_result = _partial_trial(rows, crop_map, book, vat_rate,
                        solve_matrix, parse_number, prepare_numeric_input,
                        budget_ms=min(300,positive_int('OCR_PARTIAL_DIGIT_BUDGET_MS',180)),
                        max_cells=min(3,positive_int('OCR_PARTIAL_DIGIT_MAX_CELLS',3)),
                        max_nodes=min(100000,positive_int('OCR_MATRIX_MAX_NODES',100000)),
                        methods=EXTENDED if setting('OCR_PARTIAL_DIGIT_HAUSDORFF','0') == '1' else METHODS)
                    geometry['partial_digit_trial'] = _partial_result
                    processing_log.append({'type':'operation','stage':'Partial Digit E4 shadow',
                        'message':'Гипотезы повреждённых цифр: '+str(_partial_result.get('added_hypotheses',0))+
                                  '; решения: '+str(len(_partial_result.get('matrix',{}).get('solutions',[])))+
                                  '; требуется проверка.', 'status':_partial_result['status']})
                except Exception as _partial_exc:
                    _grid_diag.caught(locals(), 'App/pipeline.py:_process_route_body:L1173')
                    geometry['partial_digit_trial'] = {'status':'error','review_only':True,
                        'error':f'{type(_partial_exc).__name__}: {_partial_exc}'}
            numeric_auto_corrections = auto_apply_consensus(
                rows,book,numeric_matrix,total,
                enabled=setting('OCR_E4_AUTO_APPLY','1') == '1')
            if numeric_auto_corrections['status']=='partial_row_repair':
                processing_log.append({'type':'operation','stage':'E4 контроль напечатанных строк',
                    'changes':numeric_auto_corrections['changes'],
                    'message':'Нечитаемые поля уточнены по независимому OCR и сумме строки: '
                              +str(len(numeric_auto_corrections['changes']))
                              +'; весь чек остаётся на проверке.'})
            if numeric_auto_corrections['status']=='applied':
                total=numeric_auto_corrections['printed_total']
                # Corrections may turn an unreadable VAT row into a valid
                # photographed value (e.g. quantity=23200, price=1).
                post_e4_vat_seed = seed_printed_vat(rows, book)
                if post_e4_vat_seed['source'] is not None:
                    vat_evidence['source'] = post_e4_vat_seed['source']
                    vat_evidence['post_e4_source_status'] = post_e4_vat_seed['status']
                printed_vat_observed = (observed_vat_text(
                    book, preferred=numeric_matrix['solutions'][0].get('vat_printed'))
                    or printed_vat_observed)
                numeric_matrix = solve_matrix(rows, book, vat_rate,
                    max_nodes=positive_int('OCR_MATRIX_MAX_NODES',100000))
                processing_log.append({'type':'operation','stage':'E4 автоматическая сверка',
                    'message':'Выбрана единственная арифметически согласованная комбинация: '
                              + str(len(numeric_auto_corrections['changes'])) + ' исправлений.'})
            if skip_secondary:
                numeric_matrix['candidate_scope'] = 'primary_only_fast_math'
                numeric_matrix['candidate_scope_note'] = (
                    'Сумма согласуется с исходным OCR, но дополнительные V5-кандидаты '
                    'для всех ячеек не собирались; это не оптическая истина.')
            elif targeted_resolved:
                numeric_matrix['candidate_scope'] = 'targeted_v5_early_only'
                numeric_matrix['candidate_scope_note'] = (
                    'Были прочитаны только адресные V5-кандидаты. При новом конфликте '
                    'математики или OCR применяется штатное восстановление.')
            elif (geometry['e4_math_target']['matrix_after'] == 'unique_math_match' and
                    original_roi_experiment.get('skipped') == 'matrix_resolved'):
                numeric_matrix['candidate_scope'] = 'early_targeted_without_full_source_scan'
                numeric_matrix['candidate_scope_note'] = (
                    'Единственное решение относится к собранным вариантам; '
                    'полный поиск альтернатив по исходным пикселям не выполнялся.')
            numeric_matrix['candidate_collection'] = {'v5_calls':candidate_calls, 'errors':candidate_failures}
            numeric_matrix['initial_status'] = initial_matrix_status
            numeric_matrix['fallback_used'] = original_roi_experiment.get('skipped') != 'matrix_resolved'
            numeric_matrix['auto_applied'] = numeric_auto_corrections
            numeric_matrix['user_action_required'] = numeric_matrix['status']=='ambiguous'
            numeric_matrix['automatic_resolution'] = (
                'consistent' if numeric_matrix['status']=='unique_math_match' and not numeric_matrix['review_required']
                else 'selected_by_confidence_review_required' if numeric_matrix['status']=='ambiguous'
                else 'unresolved_preserved_without_forced_edit')
            numeric_book_export = book.export()
            geometry['numeric_experiment'] = {
                'status':numeric_matrix['status'],
                'original_cache_cells':original_roi_experiment['cache_cells'],
                'original_cache_bytes':original_roi_experiment['cache_bytes'],
                'source_rec_calls':original_roi_experiment['rec_calls'],
                'footer_probe_calls':len(footer_variant_attempts),
                'vat_probe_calls':vat_evidence['probes'],
                'vat_source_status':vat_evidence['source_status'],
                'vat_variants':numeric_matrix['vat_variants'],
                'critical_ambiguity':numeric_matrix['critical_ambiguity'],
                'matrix_nodes':numeric_matrix['nodes_visited'],
                'matrix_bounded':numeric_matrix['search_truncated'],
                'model_ensemble':model_pool.stats()}
            if has_multiple_consistent_footer_values(numeric_matrix):
                geometry['warnings'].append('OCR печатного итога дал разные варианты; альтернативы сохранены для анализа.')
            if numeric_matrix['vat_ambiguous']:
                geometry['warnings'].append('OCR напечатанного НДС дал разные значения; альтернативы сохранены для анализа.')
            if numeric_matrix.get('vat_rate_diagnostic',{}).get('status')=='operator_calculation_anomaly':
                processing_log.append({'type':'financial_warning','stage':'Контроль НДС',
                    'message':'Напечатанный НДС расходится с расчётом по ставке, но это не ошибка OCR само по себе.'})
            if numeric_matrix['critical_ambiguity']:
                geometry['warnings'].append('Найдены разные математически согласованные комбинации цифр. Выбрана комбинация с наибольшей уверенностью OCR. Пожалуйста, проверьте цифры.')
            if any(row.get('kind')=='tax' for row in rows) and not numeric_matrix['printed_vat_observed']:
                geometry['warnings'].append('Напечатанный НДС не удалось надёжно прочитать из числовых ячеек строки НДС; сумма, рассчитанная по ставке, не подставлялась.')
            if numeric_matrix['recommended_changes']:
                geometry['warnings'].append('Матрица сохранила альтернативные цифры; исходные OCR-значения оставлены без автоматической подмены.')
            processing_log.append({'type':'operation', 'stage':'Эксперимент E1',
                'message':f"Матрица: исходных ROI {original_roi_experiment['cache_cells']}, "
                          f"повторов {original_roi_experiment['rec_calls']}, "
                          f"вариантов итога {len(numeric_matrix['footer_variants'])}, "
                          f"вариантов НДС {len(numeric_matrix['vat_variants'])}, "
                          f"матрица {numeric_matrix['status']}."})
        except Exception as exc:
            _grid_diag.caught(locals(), 'App/pipeline.py:_process_route_body:L1253')
            numeric_matrix={'status':'experiment_error','review_required':True,
                            'error':f'{type(exc).__name__}: {exc}'}
            geometry['numeric_experiment']={'status':'experiment_error'}
            geometry['warnings'].append('Дополнительная проверка альтернатив OCR завершилась ошибкой; основной результат сохранён.')
            processing_log.append({'type':'error','stage':'Эксперимент E1',
                                   'message':f'Эксперимент E1: {type(exc).__name__}: {exc}'})
    if initial_recovery['candidates'] or expanded_recovery['candidates'] or footer_recovery['candidates']:
        geometry['warnings'].append('Есть альтернативные варианты OCR чисел, требующие проверки.')
    invalid_printed = [r['row_id'] for r in rows if r.get('printed_line_match') is False]
    if invalid_printed:
        geometry['warnings'].append('Несовпадение напечатанных сумм в строках: ' + ', '.join(map(str,invalid_printed)))
    for row in rows:
        for col in ('quantity','price'):
            value = row['cells'][col]['text']
            parsed_value = number(value)
            if (col == 'price' and parsed_value is not None and parsed_value.is_finite()
                    and parsed_value != parsed_value.to_integral_value()
                    and not row['cells'][col].get('user_verified')):
                reason = 'Дробная цена: ожидается целое число; проверьте изображение.'
                row['cells'][col]['numeric_issue'] = reason
                numeric_issues.append({'row_id':row['row_id'], 'column_id':col,
                                       'text':str(value), 'reason':reason})
                geometry['warnings'].append(f'Строка {row["row_id"]}: дробная цена «{value}», проверьте цифры.')
                numeric_matrix['review_required'] = True
            if number(value) is None:
                issue = {'row_id':row['row_id'], 'column_id':col, 'text':str(value),
                         'reason':'Число не распознано в безопасном формате; исходный текст сохранён.'}
                row['cells'][col]['numeric_issue'] = issue['reason']
                numeric_issues.append(issue)
                label = 'количество' if col == 'quantity' else 'цену'
                shown = str(value) if str(value).strip() else 'пустое значение'
                geometry['warnings'].append(f'Строка {row["row_id"]}: {label} «{shown}» не удалось надёжно распознать; число не рассчитано.')
    ocr_s = time.perf_counter() - ocr_start
    _ltr.sync(_ltr_session, rows)
    profile.phase('Сборка и проверка электронного чека')
    computed = sum((Decimal(r['line_total']) for r in rows if r['line_total'] is not None), Decimal(0))
    incomplete = any(r['line_total'] is None for r in rows)
    match = not incomplete and number(total) is not None and abs(computed-number(total)) <= Decimal('0.01')
    taxes = [r for r in rows if r['kind'] == 'tax']
    product_sum = sum((Decimal(r['line_total']) for r in rows if r['kind'] == 'product' and r['line_total'] is not None), Decimal(0))
    vat_sum = sum((Decimal(r['line_total']) for r in taxes if r['line_total'] is not None), Decimal(0))
    vat_ok = None if not taxes or incomplete else abs(vat_sum-product_sum*vat_rate/100) <= Decimal('1')
    if retry_required:
        processing_log.append({'type':'check', 'stage':'Итоговая проверка',
                               'computed_total':str(computed), 'math_match':match,
                               'vat_match':vat_ok,
                               'message':f"Итоговая проверка: сумма {computed}, "
                                         f"{'совпадает' if match else 'требует проверки'}; "
                                         f"НДС {'совпадает' if vat_ok is True else 'требует проверки'}."})
    if incomplete: geometry['warnings'].append('Есть ячейки с нераспознанным количеством или ценой.')
    if total is None: geometry['warnings'].append('Печатный итог не получен однозначно; доступные OCR-варианты сохранены.')
    elif not match: geometry['warnings'].append('Сумма строк не совпадает с печатным итогом.')
    # Financial validation is orthogonal to whether printed digits were read.
    if not e4_enabled and vat_ok is False:
        geometry['warnings'].append('Сумма НДС не совпадает с расчётом по установленной ставке.')
    operator_vat_warning=('Напечатанный НДС расходится с установленной ставкой; возможна ошибка оператора.'
                           if vat_ok is False else None)
    original_data = original_png.result()
    geometry['inverse_map'] = display_path(map_path)
    problem_text = None
    try:
        from .ocr.text_debug import save_text_debug
        from .ocr.experiment_rec_trace import current_text_inputs
        text_inputs, text_dropped = current_text_inputs()
        problem_text = save_text_debug(job_dir, rows, cell_requests, image, rect, columns, current_trace(), text_inputs, text_dropped)
        if problem_text:
            processing_log.append({'type':'debug','stage':'Проблемный текст','message':f"Текст: {problem_text['suspects']} подозрительных ячеек; отчёт problem_text/report.html"})
    except Exception as exc:
        _grid_diag.caught(locals(), 'App/pipeline.py:_process_route_body:L1311')
        processing_log.append({'type':'error','stage':'Проблемный текст','message':f'{type(exc).__name__}: {exc}'})
    problem_digits = None
    if debug_perf is not None:
        from .ocr.problem_digits import save_problem_digits
        try:
            problem_digits = save_problem_digits(job_dir, rows, crop_map,
                numeric_book_export, numeric_auto_corrections, original_numeric_cache.crops,
                debug_perf.primary_numeric_inputs,
                footer_context={'image':image,'total':total,'lines':footer_lines,
                                'attempts':footer_attempts+footer_variant_attempts},
                rec_trace=current_trace(), attempt_inputs=current_inputs(),
                vat_context=vat_evidence, math_match=match)
            if problem_digits['count']:
                processing_log.extend(problem_digits.pop('log_entries',[]))
                processing_log.append({'type':'debug', 'stage':'Проблемные цифры',
                    'message':f"Фото проблемных цифровых ячеек: {problem_digits['count']}. Отчёт: {display_path(job_dir)}/problem_digits/report.html"})
            else:
                problem_digits = None
        except Exception as exc:
            _grid_diag.caught(locals(), 'App/pipeline.py:_process_route_body:L1330')
            processing_log.append({'type':'error','stage':'Проблемные цифры',
                'message':f'Не удалось сохранить фото цифровых ячеек: {type(exc).__name__}: {exc}'})
    return _grid_diag.ret(({'status': 'review' if geometry['warnings'] else 'ok', 'geometry': geometry,
            'problem_digits': problem_digits,
            'problem_text': problem_text,
            'processing_log': processing_log,
            'original': original_data, 'rectified': preview, 'rows': rows,
            'numeric_issues': numeric_issues,
             'numeric_candidate_book': numeric_book_export,
             'ocr_user_action_required': False,
             'numeric_auto_corrections': numeric_auto_corrections,
             'e4_adaptive': adaptive_info,
             'numeric_matrix': numeric_matrix,
             'original_roi_experiment': original_roi_experiment,
             'footer_variant_attempts': footer_variant_attempts,
             'vat_evidence': vat_evidence,
             'printed_vat': printed_vat_observed,
             'vat_rate_diagnostic': numeric_matrix.get('vat_rate_diagnostic'),
             'financial_warnings': [operator_vat_warning] if operator_vat_warning else [],
             'ocr_validation_status':('consistent' if match and not numeric_matrix.get('review_required',True)
                                      and geometry.get('printed_ordinals',{}).get('status') != 'review'
                                      else 'review'),
            'total': total, 'computed_total': str(computed), 'math_match': match,
            'vat': {'status': 'not_applicable' if vat_ok is None else 'match' if vat_ok else 'mismatch',
                    'rate_percent': str(vat_rate), 'amount': str(vat_sum) if taxes else None},
            'footer_ocr': footer_lines, 'footer_ocr_attempts': footer_attempts,
            'footer_focus': footer_result.get('footer_focus'), 'timings': {'geometry_s': round(geo_s, 3),
            'ocr_s': round(ocr_s, 3), 'total_s': round(time.perf_counter()-started, 3)}}), locals(), 'App/pipeline.py:_process_route_body:L1333')


def read_isolated_quantity(crop):
    """Retry a blank cell only when one isolated mark has ample whitespace."""
    gray = cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    h,w = gray.shape
    if min(h,w)<30:
        return None
    threshold = float(np.median(gray)) - 48
    ink = (gray < threshold).astype(np.uint8)
    ink[[0,-1],:] = 0
    ink[:,[0,-1]] = 0
    _,_,stats,_ = cv2.connectedComponentsWithStats(ink)
    marks = [s for s in stats[1:] if s[4]>=3]
    if len(marks)!=1:
        return None
    x,y,d,b,_ = map(int,marks[0])
    if not (10<=b<h*.55 and 2<=d<b and x>1 and x+d<w-1 and y>1 and y+b<h-1):
        return None
    m = b//2
    observed = read_line(crop[max(0,y-m):y+b+m,max(0,x-m):x+d+m])
    if observed and observed['confidence']>=.95 and re.fullmatch('[0-9]',observed['text']):
        return observed
    return None


def _boxed_variants(crop):
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    h, w = gray.shape[:2]
    for scale in (2, 3):
        up = cv2.resize(gray, (max(1, w * scale), max(1, h * scale)), interpolation=cv2.INTER_CUBIC)
        yield f'gray_x{scale}', up
        blur = cv2.GaussianBlur(up, (3, 3), 0)
        _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        yield f'otsu_x{scale}', otsu
        yield f'otsu_inv_x{scale}', 255 - otsu
        adapt = cv2.adaptiveThreshold(up, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 9)
        yield f'adapt_x{scale}', adapt
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 2))
    yield 'clahe_x3', clahe.apply(up)


def _reread_boxed_total(crop, line, value, *, deferred=None):
    best = dict(line or {})
    attempts = []
    if float(best.get('confidence') or 0) < .85:
        _check_total_variants(_boxed_variants(crop), best, value, attempts, deferred)
    return best, attempts


def _check_total_variants(variants, best, value, attempts, deferred=None):
    best_conf = float(best.get('confidence') or 0)
    consecutive = [best_conf]
    for name, im in variants:
        with rec_scope(['receipt_total'], 'grid_boxed_total_reread'):
            cand = read_line(im)
        if not cand:
            consecutive.clear()
            continue
        cand_val = number(cand.get('text'))
        cand_conf = float(cand.get('confidence') or 0)
        attempt = {'variant': name, 'text': cand.get('text'), 'confidence': cand_conf,
                   'value': str(cand_val) if cand_val is not None else None}
        if cand_val == value and cand_conf > best_conf:
            best.update(cand, reread=True, reread_variant=name)
            best_conf = cand_conf
            attempt['accepted'] = True
            attempts.append(attempt)
            if best_conf >= .95:
                break
        else:
            attempt['accepted'] = False
            attempts.append(attempt)
        if cand_val != value:
            consecutive.clear()
        else:
            consecutive.append(cand_conf)
        # A confident first repeat can wait for independent row arithmetic.
        # After a missing or conflicting read retain the three-read rule.
        first_pair = len(attempts) == 1 and len(consecutive) == 2
        if deferred is not None and (first_pair or len(consecutive) >= 3) and max(consecutive[-3:]) > .85:
            # Resume this exact iterator only if the row sum fails verification.
            deferred.append(variants)
            break


def _prices_support_footer(rows, evidence, footer):
    """Keep an observed boxed total. Never replace prices before E4 checks."""
    from .ocr.e5_single_pass import math_confirms
    if not evidence or not any(row['kind']=='tax' for row in rows):
        return False
    trial = []
    target = None
    for row in rows:
        cells = row['cells']
        if row['kind']=='product' and number(cells['price']['text']) is None:
            rid = row['row_id']
            value = number(evidence.get(rid))
            if not value or value<0 or value!=value.to_integral_value():
                return False
            target = rid, 'price', evidence[rid]
            cells = dict(cells, price=dict(cells['price'],text=evidence[rid]))
        trial.append(dict(row,cells=cells))
    return target is not None and math_confirms(
        trial,*target,printed_total=footer['total'],footer_attempts=footer['attempts'],
        vat_rate=setting('OCR_VAT_RATE_PERCENT','16'),parse=number)


def _confirm_boxed_total(footer, rows, deferred):
    value = Decimal(footer['total'])
    crop = footer.pop('_verification_crop', None)
    if (crop is not None and any(row['line_total'] is None for row in rows)
            and footer['lines'][0]['confidence'] >= .90 and len(crop) >= 18):
        # Missing prices prevent arithmetic confirmation. Keep optical evidence
        # for numeric recovery only if a second crop agrees.
        from .ocr.engine import inference_lane
        with inference_lane('footer'), rec_scope(['receipt_total'], 'grid_boxed_total_verify'):
            check = read_line(crop[2:-2])
        if check and check['confidence'] >= .90 and number(check['text']) == value:
            footer['attempts'][0]['optical_confirmation'] = check
            return True
    matches = (all(row['line_total'] is not None for row in rows)
               and sum(Decimal(row['line_total']) for row in rows) == value)
    if deferred:
        variants = deferred.pop()
        if not matches:
            from .ocr.engine import inference_lane
            with inference_lane('footer'):
                _check_total_variants(variants, footer['lines'][0], value,
                                      footer['attempts'][0]['reread_attempts'])
        else:
            footer['attempts'][0]['confirmed_by_row_sum'] = True
    # A higher confidence for the same number cannot resolve a mismatch.
    # Preserve the independent printed-footer recovery path in that case.
    return matches


def _box_matches_cells(readouts,count,total):
    amount = Decimal(0)
    for row in range(1,count+1):
        q,p = (number(readouts[row,k]['text']) for k in ('quantity','price'))
        if q is None or p is None or q<=0 or p<=0:
            return False
        amount += q*p
    return amount==number(total)


def _short_boxed_total(image,polygon,bottom):
    """Reuse the idle second numeric session on short tables only."""
    from .ocr import engine
    model = 'v6_tiny_cyrillic_optional'
    if ('extra_numeric',model) not in engine._models:
        return None
    with engine.inference_lane('extra_numeric'):
        token = engine._NAME_MODEL.set(model)
        try:
            result = read_boxed_total(image,polygon,bottom,tiny=True)
        except Exception as exc:
            report_issue(source='footer',operation='tiny_box',kind='model_exception',
                         error=exc,fallback='v5')
            return None
        finally:
            engine._NAME_MODEL.reset(token)
    if result:
        result['tiny_box'] = True
        result['attempts'][0]['model_id'] = result['lines'][0].get('model_id') or model
    return result


def read_boxed_total(image, polygon, bottom, *, deferred=None, tiny=False):
    """Read the printed amount along its curved borders, without text detection."""
    if polygon is None or len(polygon)<4 or len(polygon)%2:
        return None
    top, lower = np.split(polygon,2)
    lower = lower[::-1]
    width = round(np.linalg.norm(top[-1]-top[0]))
    height = round(np.median(np.linalg.norm(top-lower,axis=1)))
    # bottom is the lowest point across ALL columns, not the right-hand
    # boundary of the amount. The polygon already shares the local grid edge.
    if width < 35 or height < 12:
        return None
    def sample(edge):
        d = np.r_[0,np.cumsum(np.linalg.norm(np.diff(edge,axis=0),axis=1))]
        return np.stack([np.interp(np.linspace(0,d[-1],width),d,v) for v in edge.T],axis=1)
    xy = np.linspace(sample(top),sample(lower),height).astype(np.float32)
    crop = cv2.remap(image,xy[1:-1,1:-1],None,cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE)
    with rec_scope(['receipt_total'], 'grid_boxed_total'):
        # The column includes the entire amount. A second ink crop can discard
        # the thousands group when a space or a shadow splits the digits.
        line = None
        if tiny and setting('OCR_INTEGER_CNN','1') == '1':
            from .ocr.thermal_digits import read_total
            from .ocr.experiment_rec_trace import record_rec
            start = time.perf_counter()
            try:
                line = read_total(crop)
            except Exception as exc:
                report_issue(source='footer',operation='thermal_total',kind='model_exception',
                             error=exc,fallback='tiny')
            record_rec(model='footer_mlp', ms=(time.perf_counter()-start)*1000,
                       image=crop, success=line is not None)
        if line is None:
            line = read_line(crop)
    if not line or line['confidence'] < (.92 if tiny else .65):
        return None
    value = number(line['text'])
    if value is None or value <= 0 or value.as_tuple().exponent < -2:
        return None
    line, reread_attempts = _reread_boxed_total(crop, line, value, deferred=deferred)
    line['bbox'] = [top[0].tolist(),top[-1].tolist(),lower[-1].tolist(),lower[0].tolist()]
    attempt = dict(strategy='grid_boxed_total',total=str(value),lines=[line], reread_attempts=reread_attempts)
    return dict(boxed=True,total=str(value),lines=[line],attempts=[attempt],y_bottom=bottom,
                _verification_crop=crop if not reread_attempts else None,
                footer_focus=dict(status='grid_boxed_total',accepted=True,result=str(value)))


def read_printed_footer(image, y_bottom, rows=(), *, footer_guide=None):
    """Read photographed footer independently; optional legacy sum evidence."""
    def read_footer_line(source_crop):
        # Only change OCR pixels when a separated currency glyph is confirmed.
        # Uncertain crops retain the original image, including all digits.
        prepared, roi = prepare_numeric_input(source_crop, 'price')
        removed = roi.get('currency_removed_before_ocr', False)
        result = read_line(prepared if removed else source_crop)
        if result is not None:
            result['currency_crop'] = {
                'removed_before_ocr': bool(removed),
                'status': roi.get('currency_crop_status', 'not_confirmed'),
                'ocr_roi_bbox': roi.get('ocr_roi_bbox') if removed else None,
            }
        return result
    # FOCUSED_FOOTER_EXPERIMENT_V1: optical evidence strictly between source rules.
    focused_attempt=None
    focus_info={'status':'disabled'}
    if setting('OCR_FOOTER_FOCUS_ENABLE','1') == '1':
        def focused_reader(crop):
            with rec_scope(['receipt_total'], 'printed_footer_focused'):
                return read_footer_line(crop)
        min_conf=float(setting('OCR_FOOTER_FOCUS_MIN_CONF','0.86'))
        # A recovered VAT row can extend the table after this guide was built.
        # Do not read that newly recovered row as though it were the footer.
        current_guide=footer_guide
        if (current_guide and abs(float(current_guide['grid_bottom_y'])-y_bottom) >
                max(12,float(current_guide['last_row_height'])*.6)):
            current_guide=None
        focused=attempt_focused_footer(image,current_guide,focused_reader,number,
                                       min_confidence=min_conf)
        focus_info={**focused['diagnostics'],
                    'accepted':focused['accepted'],
                    'result':focused['total']}
        focused_attempt=focused['attempt']
        if not focused['accepted'] and focused_attempt and rows and all(r['line_total'] is not None for r in rows):
            observed = number(focused_attempt.get('unaccepted_numeric_candidate'))
            calculated = sum((Decimal(r['line_total']) for r in rows), Decimal(0))
            if observed is not None and abs(calculated-observed) <= Decimal('0.01'):
                x0,y0,x1,y1 = focused_attempt['source_roi_bbox']
                line = {'text':focused_attempt['text'], 'confidence':focused_attempt['confidence'],
                        'bbox':[[x0,y0],[x1,y0],[x1,y1],[x0,y1]]}
                focused_attempt.update(total=str(observed), lines=[line], status='accepted_by_arithmetic')
                focus_info.update(accepted=True, result=str(observed))
                return {'total':str(observed), 'lines':[line], 'attempts':[focused_attempt],
                        'y_bottom':y_bottom, 'footer_focus':focus_info}
        if focused['accepted']:
            return {'total':focused['total'],'lines':focused['lines'],
                    'attempts':[focused_attempt], 'y_bottom':y_bottom,
                    'footer_focus':focus_info}
    footer_top = max(0,y_bottom-20)
    # All footer recognitions are attributable to one printed total.
    def footer_read_line(source_crop):
        with rec_scope(['receipt_total'],'printed_footer_primary'):
            return read_footer_line(source_crop)
    def footer_read_full(source_crop, **kwargs):
        with rec_scope(['receipt_total'],'printed_footer_detector'):
            return read_full(source_crop, **kwargs)
    footer = image[footer_top:min(image.shape[0], y_bottom+max(55,int(image.shape[1]*.09))), :]
    footer_left = int(image.shape[1]*.45)
    total_crop = footer[:,footer_left:]
    def read_total(scale, *, fast=False):
        sample = cv2.resize(total_crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC) if scale != 1 else total_crop
        if not sample.size:
            lines = []
        elif fast:
            lines = footer_read_full(sample, footer_mode=True)
        else:
            lines = footer_read_full(sample)
        for line in lines:
            line['bbox'] = [[x/scale+footer_left, y/scale+footer_top] for x,y in line['bbox']]
        # Numeric blocks at the right of the same baseline form the printed
        # total (e.g. OCR separates "5" and "730,00").
        numeric = [x for x in lines if re.fullmatch(r'[\d\s,.]+\s*[TТ₸]?', x['text'].strip()) and
                   x['confidence'] >= .5 and
                   min(p[0] for p in x['bbox']) >= image.shape[1]*.45 and
                   number(x['text']) is not None and number(x['text']) > 0]
        numeric.sort(key=lambda x: min(p[0] for p in x['bbox']))
        if numeric:
            # The footer crop can contain the last product/VAT row. Select
            # the numeric baseline closest to the table's lower boundary.
            anchor = min(numeric, key=lambda x: abs(sum(p[1] for p in x['bbox'])/len(x['bbox']) - y_bottom))
            top = min(p[1] for p in anchor['bbox'])
            same_line = [x for x in numeric if abs(min(p[1] for p in x['bbox'])-top)<12]
            candidate = number(''.join(x['text'] for x in same_line))
            if candidate is not None: return str(candidate), lines, min(x['confidence'] for x in same_line)
        return None, lines, 0.0
    current_sum = sum((Decimal(r['line_total']) for r in rows if r['line_total'] is not None), Decimal(0))
    fast_x = int(image.shape[1]*.50)
    fast_top, fast_bottom = max(0,y_bottom+2), min(image.shape[0], y_bottom+int(image.shape[1]*.05))
    direct = footer_read_line(image[fast_top:fast_bottom,fast_x:])
    footer_attempts = [focused_attempt] if focused_attempt is not None else []
    total, footer_lines = None, []
    if direct:
        direct['bbox'] = [[fast_x,fast_top], [image.shape[1],fast_top],
                          [image.shape[1],fast_bottom], [fast_x,fast_bottom]]
        candidate = number(direct['text']) if re.fullmatch(r'[\d\s,.]+\s*[TТ₸]?', direct['text'].strip()) else None
        footer_attempts.append({'strategy':'single_line', 'total':str(candidate) if candidate is not None else None, 'lines':[direct]})
        if (candidate is not None and (direct['confidence'] >= .93 or
                (bool(rows) and all(r['line_total'] is not None for r in rows)
                 and abs(current_sum-candidate) <= Decimal('0.01')))):
            total, footer_lines = str(candidate), [direct]
        # An independent recognizer can confirm a readable but sub-threshold
        # amount before trying multiple crops and detector-based recognition.
        if total is None and candidate is not None and candidate > 0:
            source_crop = image[fast_top:fast_bottom,fast_x:]
            prepared, roi = prepare_numeric_input(source_crop, 'price')
            if not roi.get('currency_removed_before_ocr', False):
                prepared = source_crop
            with rec_scope(['receipt_total'], 'printed_footer_v6_confirmation'):
                check = ExperimentModelPool().recognize(
                    'v6_tiny_cyrillic_optional', prepared, 'printed_footer_v6_confirmation')
            check_text = str(check.get('text') or '').strip()
            check_value = number(check_text) if re.fullmatch(r'[\d\s,.]+\s*[TТт₸]?', check_text) else None
            check_confidence = check.get('confidence')
            matched = (check_value is not None and check_value > 0 and
                       abs(check_value-candidate) <= Decimal('0.01'))
            footer_attempts.append({'strategy':'v6_tiny_cyrillic_confirmation',
                'model_id':'v6_tiny_cyrillic_optional', 'text':check_text,
                'confidence':check_confidence, 'total':str(check_value) if check_value is not None else None,
                'matched':matched, 'wall_ms':check.get('wall_ms'),
                'lines':[{**check, 'bbox':direct['bbox']}],
                **({'error':check['error']} if check.get('error') else {})})
            if matched:
                total, footer_lines = str(candidate), [direct]
    # The printed baseline can slope above the lowest table intersection.
    # Try small overlapping footer crops before invoking the costly detector.
    # Agreement never changes product values or hides a sum mismatch.
    if total is None:
        candidates = []
        for frac, offset, height in ((.45, -20, .06), (.50, -25, .08)):
            left = int(image.shape[1]*frac)
            top = max(0, y_bottom+offset)
            bottom = min(image.shape[0], top+int(image.shape[1]*height))
            line = footer_read_line(image[top:bottom, left:])
            if not line:
                continue
            line['bbox'] = [[left,top], [image.shape[1],top], [image.shape[1],bottom], [left,bottom]]
            candidate = number(line['text']) if re.fullmatch(r'[\d\s,.]+\s*[TТ₸]?', line['text'].strip()) else None
            footer_attempts.append({'strategy':'compact_line', 'total':str(candidate) if candidate is not None else None, 'lines':[line]})
            if candidate is None or candidate <= 0:
                continue
            if line['confidence'] >= .93 or (bool(rows) and all(r['line_total'] is not None for r in rows) and abs(current_sum-candidate) <= Decimal('0.01')):
                total, footer_lines = str(candidate), [line]
                break
            if line['confidence'] >= .80:
                if any(value == candidate for value in candidates):
                    total, footer_lines = str(candidate), [line]
                    break
                candidates.append(candidate)
    if total is None:
        try:
            total, footer_lines, total_confidence = read_total(1, fast=True)
            footer_attempts.append({'strategy':'fast_detector', 'scale':1, 'total':total,
                                    'confidence':total_confidence, 'lines':footer_lines})
        except Exception as exc:
            total, footer_lines, total_confidence = None, [], 0.0
            footer_attempts.append({'strategy':'fast_detector', 'scale':1,
                                    'error':f'{type(exc).__name__}: {exc}'})
        if total is None or (total_confidence < .85 and not (bool(rows) and all(r['line_total'] is not None for r in rows) and abs(current_sum-number(total)) <= Decimal('0.01'))):
            total, footer_lines, total_confidence = read_total(1)
            footer_attempts.append({'strategy':'standard_detector', 'scale':1, 'total':total,
                                    'confidence':total_confidence, 'lines':footer_lines})
        # A reliable printed total is evidence in its own right. A mismatch can
        # come from a product cell, so don't keep rerunning the footer for it.
        if total is None or (total_confidence < .85 and abs(current_sum - number(total)) > Decimal('0.01')):
            second_total, second_lines, second_confidence = read_total(2)
            footer_attempts.append({'scale':2, 'total':second_total, 'confidence':second_confidence, 'lines':second_lines})
            if second_total is not None and (total is None or second_confidence > total_confidence):
                total, footer_lines = second_total, second_lines
    return {'total':total, 'lines':footer_lines, 'attempts':footer_attempts,
            'y_bottom':y_bottom, 'footer_focus':focus_info}


def table_source_bottom(rect, xs, ys):
    last_y = min(rect.map_y.shape[0]-1, max(0, ys[-1]))
    if rect.method == 'original_cells':
        return int(max(np.max(cell_polygon(rect, len(ys)-2, k)[34:51, 1])
                       for k in range(len(xs)-1)) + rect.info['source_offset'][1])
    return int(np.max(rect.map_y[last_y, max(0,xs[0]):min(rect.map_y.shape[1],xs[-1])]))


def _confirmed_v5(rows, collected, keys, total, attempts, vat_rate):
    from .ocr.e5_single_pass import math_confirms
    confirmed = set()
    # Skip duplicate E5 reads only when a full set of independent observations
    # agrees with the printed footer, line totals and VAT. E4 still decides edits.
    if len(keys) > 1 and not collected.get('errors'):
        values = {}
        for item in collected['observations']:
            key = item['row_id'], item['field']
            if key not in keys:
                continue
            value = parse_number(item['text'])
            if (not value or value < 0 or (item.get('confidence') or 0) < .95
                    or (key[1]=='price' and value != value.to_integral_value())
                    or (key in values and values[key] != value)):
                break
            values[key] = value
        else:
            if len(values) == len(keys):
                trial = [dict(row, cells={
                    field: dict(cell, text=str(values[row['row_id'],field]))
                    if (row['row_id'],field) in values else cell
                    for field,cell in row['cells'].items()}) for row in rows]
                if math_confirms(trial, *keys[0], str(values[keys[0]]), printed_total=total,
                                 footer_attempts=attempts, vat_rate=vat_rate, parse=parse_number):
                    return set(keys)
    for item in collected['observations']:
        key = item['row_id'], item['field']
        if key not in keys:
            continue
        value = parse_number(item['text'])
        if value is None or (key[1]=='price' and value != value.to_integral_value()):
            continue
        if math_confirms(rows, *key, item['text'], printed_total=total,
                         footer_attempts=attempts, vat_rate=vat_rate, parse=parse_number):
            confirmed.add(key)
    return confirmed


def collect_v5_candidates(crops):
    """Independent numeric observations; called only after footer recognition."""
    out={'observations':[], 'errors':[], 'attempted':set()}
    for (row_id,field),crop in crops.items():
        if field not in ('quantity','price','printed_total'):continue
        out['attempted'].add((row_id,field))
        try:
            with rec_scope([(row_id,field)], 'v5_numeric_candidate'):
                prepared,roi = prepare_numeric_input(crop,field)
                alternative=read_line(prepared)
            if alternative:
                out['observations'].append({'row_id':row_id,'field':field,
                                            'text':alternative['text'],
                                            'confidence':alternative['confidence'], 'numeric_roi':roi})
                if field == 'price' and not roi.get('currency_removed_before_ocr'):
                    price_crop=prepare_price_candidate(crop,alternative['text'])
                    if price_crop is not None:
                        with rec_scope([(row_id,field)], 'price_digits_candidate'):
                            item=read_line(price_crop)
                        if item and item.get('text'):
                            out['observations'].append({'row_id':row_id,'field':field,
                                'text':item['text'],'confidence':item.get('confidence'),
                                'model_id':'v5_cyrillic_mobile',
                                'path':'price_digits_candidate'})
        except Exception as exc:
            out['errors'].append({'row_id':row_id,'field':field,
                                  'error':f'{type(exc).__name__}: {exc}'})
    return out
