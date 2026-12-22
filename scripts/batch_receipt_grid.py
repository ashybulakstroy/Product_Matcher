"""Batch-run the App/grid receipt-grid route over a folder of output cases.

Deduplicates input photos by SHA-256, loads the three models once, runs the
production grid route per unique photo (CPU), and writes a standalone HTML
report with embedded overlays and a legend.
"""
import argparse
import base64
import hashlib
import html
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__" and "--single-runtime" in sys.argv[1:]:
    sys.path.insert(0, str(ROOT / ".venv/grid-directml"))
sys.path.insert(0, str(ROOT / "App" / "grid"))

from long_receipt_grid import FairScanPaper, LongReceiptFallback, add_grid_options, grid_runner  # noqa: E402
from receipt_grid_pipeline import elapsed, model, solve  # noqa: E402
from receipt_roi_validator import ReceiptValidator  # noqa: E402


def read_image(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def unique_cases(base):
    seen, cases = {}, []
    for folder in sorted(p for p in base.iterdir() if p.is_dir()):
        photo = folder / "original.png"
        if not photo.exists():
            photo = folder / "input.bin"
        if not photo.exists():
            continue
        digest = hashlib.sha256(photo.read_bytes()).hexdigest()
        if digest in seen:
            continue
        seen[digest] = folder.name
        cases.append({"case": folder.name, "photo": photo, "sha256": digest})
    return cases


COLORS = {
    "cells": (255, 0, 255),
    "roi": (255, 160, 0),
    "paper": (0, 190, 0),
    "rules": (0, 140, 255),
}


def draw_overlay(image, result, paper):
    vis = image.copy()
    roi = result.get("roi")
    if roi:
        cv2.rectangle(vis, (int(roi[0]), int(roi[1])), (int(roi[2]), int(roi[3])), COLORS["roi"], 3)
    for rule in result.get("rules", []):
        pts = np.rint(np.asarray(rule["polyline"], np.float64)).astype(np.int32)
        if len(pts) >= 2:
            cv2.polylines(vis, [pts], False, COLORS["rules"], 2, cv2.LINE_AA)
    for cell in result.get("cells", []):
        pts = np.rint(np.asarray(cell, np.float64)).astype(np.int32)
        if len(pts) >= 3:
            cv2.polylines(vis, [pts], True, COLORS["cells"], 2, cv2.LINE_AA)
    if paper and paper.get("outline"):
        pts = np.rint(np.asarray(paper["outline"], np.float64)).astype(np.int32)
        cv2.polylines(vis, [pts], True, COLORS["paper"], 3, cv2.LINE_AA)
    return vis


def overlay_png_bytes(image, result, paper, max_side=1100):
    vis = draw_overlay(image, result, paper)
    h, w = vis.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    if scale < 1.0:
        vis = cv2.resize(vis, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, 82])
    return base64.b64encode(buf.tobytes()).decode("ascii") if ok else ""


def build_html(rows, meta):
    esc = html.escape
    cards = []
    for row in rows:
        r = row["result"]
        paper = r.get("paper")
        stat = (
            f"state: {esc(str(r.get('state')))} · route: {esc(str(r.get('route')))} · "
            f"PicoDet: {esc(r.get('picodet_backend','cpu'))} · "
            f"строк: {r.get('row_count', 0)} · столбцов: {r.get('columns', 0)} · "
            f"ячеек: {len(r.get('cells', []))} · {row['total_ms']:.0f} мс"
        )
        reasons = ", ".join(r.get("reasons", [])) or "—"
        paper_rows = ""
        if paper:
            paper_rows = (
                f"<tr><td>Контур бумаги</td><td>{esc(str(paper.get('outline')))}</td></tr>"
                f"<tr><td>ratio / fill / usable</td><td>{paper.get('ratio'):.3f} / "
                f"{paper.get('fill'):.3f} / {paper.get('usable')}</td></tr>"
            )
        fastest = r.get("routing", {}).get("decision") == "fastest_grid"
        variant = "FastestDet + " + r["routing"]["fastest_decision"] if fastest else r.get("route","")
        locator = "FastestDet" if fastest else ("FairScan" if r.get("paper") else "PicoDet")
        cards.append(
            f"<article><h2>{esc(row['case'])}</h2>"
            f"<p>{stat}</p><p>reasons: {esc(reasons)}</p>"
            f"<img loading='lazy' alt='{esc(row['case'])}' src='data:image/jpeg;base64,{row['image']}'>"
            f"<p>Вариант {esc(variant)}. Розовый — ячейки Grid Maker. "
            f"Оранжевый — печатные линии ({'геометрия' if r.get('route')=='geometry' else 'U-Net'}). "
            f"Голубой — область {locator}. Зелёный — контур бумаги FairScan. "
            "Линии могут перекрываться.</p>"
            f"<table><tr><th>Поле</th><th>Значение</th></tr>"
            f"<tr><td>SHA-256</td><td><code>{esc(row['sha256'])}</code></td></tr>"
            f"<tr><td>Размер</td><td>{row['width']} × {row['height']}</td></tr>"
            f"<tr><td>Строк / столбцов / ячеек</td><td>{r.get('row_count', 0)} / "
            f"{r.get('columns', 0)} / {len(r.get('cells', []))}</td></tr>"
            f"{paper_rows}</table></article>"
        )
    legend = (
        "<section><h2>Легенда</h2><ul>"
        "<li><span style='color:#ff00ff'>■</span> <b>Ячейки сетки</b> — найденные ячейки товарной таблицы.</li>"
        "<li><span style='color:#00a0ff'>■</span> <b>ROI</b> — прямоугольник области обработки (стол/чек).</li>"
        "<li><span style='color:#00be00'>■</span> <b>Контур бумаги</b> — оценка границ чека моделью FairScan (если маршрут её использовал).</li>"
        "<li><span style='color:#ff8c00'>■</span> <b>Печатные линии</b> — линии сетки (строки/столбцы).</li>"
        "</ul><p>Линии разных цветов могут перекрываться. Цвета наложены поверх исходного фото для наглядности; "
        "отсутствие линий означает, что сетка не построена или ячейки не найдены.</p></section>"
    )
    return (
        "<!doctype html><html lang='ru'><head><meta charset='utf-8'>"
        "<meta name='viewport' content='width=device-width,initial-scale=1'>"
        "<title>Пакетная обработка: сетка чеков</title><style>"
        "body{font:15px/1.45 system-ui;background:#f4f6f9;color:#182334;margin:0}"
        "main{max-width:1500px;margin:auto;padding:24px}"
        "section,article{background:#fff;border:1px solid #d9e0e9;border-radius:10px;padding:18px;margin:16px 0}"
        "img{max-width:100%;height:auto;border:1px solid #d9e0e9;border-radius:6px}"
        "table{border-collapse:collapse;width:100%;margin-top:10px}"
        "td,th{border:1px solid #d9e0e9;padding:6px;text-align:left;vertical-align:top;font-size:13px}"
        "code{word-break:break-all}"
        "</style></head><body><main>"
        f"<h1>Пакетная обработка чеков: сетка</h1>"
        f"<section><h2>Итог</h2><p>Источник: <code>{esc(meta['base'])}</code>. "
        f"Уникальных фото: {meta['unique']}. Обработано: {len(rows)}. "
        f"Модели загружены за {meta['load_ms']:.0f} мс. Всего: {meta['total_ms']:.0f} мс.</p>"
        f"<p>Команда: <code>{esc(meta['command'])}</code></p></section>"
        f"{legend}{''.join(cards)}</main></body></html>"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base", type=Path, help="каталог data/output проекта №36")
    parser.add_argument("--limit", type=int, default=0, help="обработать только N первых (0 = все)")
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "пакет_чеков_сетка.html")
    parser.add_argument("--data", type=Path, default=ROOT / "reports" / "пакет_чеков_сетка_данные.json")
    add_grid_options(parser)
    args = parser.parse_args()

    base = args.base
    if not base.is_dir():
        raise SystemExit(f"Нет каталога: {base}")
    cases = unique_cases(base)
    if args.limit:
        cases = cases[: args.limit]

    cv2.setNumThreads(4)
    load_start = time.perf_counter()
    with grid_runner(fast_grid=args.fast_grid, cpu=args.cpu, fastest=args.fastest) as (solver, detector):
        run_batch(args, cases, load_start, solver, detector)


def run_batch(args, cases, load_start, solver, detector):
    base = args.base
    paper_model = FairScanPaper()
    segmenter = model(threads=args.unet_threads)
    segmenter.early_exit = args.early_exit and args.fast_grid
    blank = np.full((256, 192, 3), 255, np.uint8)
    paper_model.locate(blank)
    detector.table(blank)
    load_ms = elapsed(load_start)

    rows, total_start = [], time.perf_counter()
    for idx, case in enumerate(cases, 1):
        begin = time.perf_counter()
        image = read_image(case["photo"])
        if image is None:
            print(f"[{idx}/{len(cases)}] {case['case']} SKIP (decode)", flush=True)
            continue
        read_ms = elapsed(begin)
        solved = solver(
            image, detector, segmenter, begin=begin,
            missing_table_fallback=LongReceiptFallback(paper_model),
        )
        solved["timings_ms"]["read_decode"] = read_ms
        total_ms = elapsed(begin)
        row = {
            "case": case["case"], "sha256": case["sha256"],
            "width": int(image.shape[1]), "height": int(image.shape[0]),
            "total_ms": total_ms, "result": solved,
            "image": overlay_png_bytes(image, solved, solved.get("paper")),
        }
        rows.append(row)
        print(f"[{idx}/{len(cases)}] {case['case']} state={solved.get('state')} "
              f"route={solved.get('route')} cells={len(solved.get('cells', []))} "
              f"{total_ms:.0f}ms", flush=True)

    meta = {
        "base": str(base), "unique": len(cases), "load_ms": load_ms,
        "total_ms": elapsed(total_start),
        "command": f"{sys.executable} {Path(__file__).name} {base}" + (" --cpu" if args.cpu else "") + (" --no-fast-grid" if not args.fast_grid else "") + (" --single-runtime" if args.single_runtime else ""),
    }
    args.data.parent.mkdir(parents=True, exist_ok=True)
    args.data.write_text(json.dumps({"meta": meta, "rows": rows}, ensure_ascii=False, indent=2),
                         encoding="utf8")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(build_html(rows, meta), encoding="utf8")
    print("report", args.report, args.report.stat().st_size)
    print("data", args.data, args.data.stat().st_size)


if __name__ == "__main__":
    main()
