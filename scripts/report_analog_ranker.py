"""Build the standalone HTML report for the documentary-analog ranker.

Run from the repository root:
    python -m scripts.report_analog_ranker

The report uses only committed data in ``reports/analog_20261230`` and the
model artifact in ``App/invoicing/analog_ranker.json``.  All charts are inline
SVG and all tables are embedded, so the resulting HTML has no external assets.
"""
from __future__ import annotations

import html
import json
import math
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "reports" / "analog_20261230"
OUTPUT = DATA_DIR / "analog_ranker_report.html"
MODEL_PATH = ROOT / "App" / "invoicing" / "analog_ranker.json"

REPLAY_PATH = DATA_DIR / "replay_result.json"
FRESH1_PATH = DATA_DIR / "full_fresh3.json"
FRESH2_PATH = DATA_DIR / "full_fresh4.json"
TOP3_PATH = DATA_DIR / "top3_examples.json"

COLORS = {
    "blue": "#2563eb",
    "green": "#16a34a",
    "teal": "#0f766e",
    "orange": "#d97706",
    "red": "#b91c1c",
    "gray": "#64748b",
    "dark": "#1e293b",
    "grid": "#dbe4ee",
}


def esc(value) -> str:
    return html.escape(str(value), quote=True)


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def fmt_num(value, digits=2):
    if value is None:
        return "—"
    return f"{float(value):.{digits}f}"


def fmt_prob(value):
    if value is None:
        return "—"
    return f"{float(value) * 100:.2f}%"


def row_probability(row):
    if row.get("analog_probability") is not None:
        return float(row["analog_probability"])
    for reason in row.get("reasons") or []:
        match = re.search(r"вероятность\s+(\d+)%", reason)
        if match:
            return int(match.group(1)) / 100.0
    return None


def svg_threshold_chart(metrics):
    curve = metrics["threshold_curve_cv"]
    points = [curve[key] for key in sorted(curve, key=float)]
    width, height = 680, 380
    left, right, top, bottom = 62, 24, 24, 58
    x_min, x_max = 0.20, 0.70
    y_min, y_max = 0.80, 0.96

    def sx(value):
        return left + (float(value) - x_min) / (x_max - x_min) * (width - left - right)

    def sy(value):
        return top + (y_max - float(value)) / (y_max - y_min) * (height - top - bottom)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Кривая Precision, Recall и F1 по порогу вероятности">'
    ]
    # Grid and y labels
    for tick in [0.80, 0.84, 0.88, 0.92, 0.96]:
        y = sy(tick)
        parts.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{width - right}" y2="{y:.2f}" '
            f'stroke="{COLORS["grid"]}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" '
            f'font-size="11" fill="{COLORS["gray"]}">{tick:.2f}</text>'
        )
    # X axis and labels
    axis_y = height - bottom
    parts.append(
        f'<line x1="{left}" y1="{axis_y}" x2="{width - right}" y2="{axis_y}" '
        f'stroke="{COLORS["dark"]}" stroke-width="1.2"/>'
    )
    for tick in [0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]:
        x = sx(tick)
        parts.append(
            f'<line x1="{x:.2f}" y1="{axis_y}" x2="{x:.2f}" y2="{axis_y + 5}" '
            f'stroke="{COLORS["dark"]}" stroke-width="1"/>'
        )
        label = f"{tick:.2f}" if tick in {0.20, 0.30, 0.40, 0.50, 0.60, 0.70} else ""
        if label:
            parts.append(
                f'<text x="{x:.2f}" y="{axis_y + 20}" text-anchor="middle" '
                f'font-size="11" fill="{COLORS["gray"]}">{label}</text>'
            )
    parts.append(
        f'<text x="{(left + width - right) / 2:.1f}" y="{height - 12}" text-anchor="middle" '
        f'font-size="12" fill="{COLORS["dark"]}">Порог вероятности</text>'
    )
    # Selected threshold line
    x30 = sx(0.30)
    parts.append(
        f'<line x1="{x30:.2f}" y1="{top}" x2="{x30:.2f}" y2="{axis_y}" '
        f'stroke="{COLORS["gray"]}" stroke-width="1.8" stroke-dasharray="6 5"/>'
    )
    parts.append(
        f'<text x="{x30 + 8:.2f}" y="{top + 14}" font-size="11" '
        f'fill="{COLORS["gray"]}">выбран порог 0.30</text>'
    )
    series = [
        ("precision", COLORS["blue"], "Precision (точность)"),
        ("recall", COLORS["green"], "Recall (полнота)"),
        ("f1", COLORS["orange"], "F1-мера"),
    ]
    for key, color, label in series:
        coords = " ".join(f"{sx(item['threshold']):.2f},{sy(item[key]):.2f}" for item in points)
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.4" '
            f'stroke-linejoin="round" stroke-linecap="round" points="{coords}"/>'
        )
        for item in points:
            cx, cy = sx(item["threshold"]), sy(item[key])
            parts.append(
                f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="3.2" fill="{color}" '
                f'stroke="white" stroke-width="1">'
                f'<title>{esc(label)} при пороге {item["threshold"]:.2f}: '
                f'{item[key]:.4f}</title></circle>'
            )
    parts.append("</svg>")
    return "".join(parts)


def svg_weight_chart(model):
    features = model["features"]
    labels = model["feature_labels"]
    weights = model["weights"]
    nonzero = [(f, float(weights[f])) for f in features if abs(float(weights[f])) > 1e-9]
    nonzero.sort(key=lambda item: item[1])
    width = 920
    row_h = 24
    top, bottom = 34, 24
    height = top + bottom + row_h * len(nonzero)
    left, right = 320, 76
    x_min, x_max = -3.0, 15.0

    def sx(value):
        return left + (value - x_min) / (x_max - x_min) * (width - left - right)

    zero_x = sx(0.0)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Ненулевые веса признаков ранжировщика">'
    ]
    for tick in [-2, 0, 2, 4, 6, 8, 10, 12, 14]:
        x = sx(tick)
        parts.append(
            f'<line x1="{x:.2f}" y1="{top - 10}" x2="{x:.2f}" y2="{height - bottom}" '
            f'stroke="{COLORS["grid"] if tick else COLORS["gray"]}" '
            f'stroke-width="{1 if tick else 1.4}"/>'
        )
        parts.append(
            f'<text x="{x:.2f}" y="{top - 16}" text-anchor="middle" '
            f'font-size="10" fill="{COLORS["gray"]}">{tick}</text>'
        )
    for index, (feature, weight) in enumerate(nonzero):
        y = top + index * row_h + row_h / 2
        bar_w = abs(sx(weight) - zero_x)
        if bar_w < 1.5:
            bar_w = 1.5
        x = zero_x if weight >= 0 else zero_x - bar_w
        color = COLORS["teal"] if weight >= 0 else COLORS["red"]
        label = labels.get(feature, feature)
        parts.append(
            f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" '
            f'font-size="11" fill="{COLORS["dark"]}">{esc(label)}</text>'
        )
        parts.append(
            f'<rect x="{x:.2f}" y="{y - 7:.2f}" width="{bar_w:.2f}" height="14" '
            f'rx="2" fill="{color}"><title>{esc(label)} ({esc(feature)}): '
            f'вес {weight:+.6f}</title></rect>'
        )
        if weight >= 0:
            parts.append(
                f'<text x="{x + bar_w + 6:.2f}" y="{y + 4:.2f}" '
                f'font-size="10" fill="{COLORS["dark"]}">{weight:+.4f}</text>'
            )
        else:
            parts.append(
                f'<text x="{zero_x + 6:.2f}" y="{y + 4:.2f}" '
                f'font-size="10" fill="{COLORS["dark"]}">{weight:+.4f}</text>'
            )
    parts.append("</svg>")
    return "".join(parts)


def svg_contribution_chart(items):
    items = sorted(items, key=lambda item: float(item["contribution"]))
    width = 900
    row_h = 28
    top, bottom = 26, 22
    height = top + bottom + row_h * len(items)
    left, right = 310, 76
    max_abs = max((abs(float(item["contribution"])) for item in items), default=1.0)
    scale_max = max(0.5, math.ceil(max_abs * 2) / 2)

    def sx(value):
        mid = left + (width - left - right) / 2
        return mid + value / scale_max * ((width - left - right) / 2)

    zero_x = sx(0.0)
    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Вклад признаков в логит ранжировщика">'
    ]
    for tick in [-scale_max, -scale_max / 2, 0, scale_max / 2, scale_max]:
        x = sx(tick)
        parts.append(
            f'<line x1="{x:.2f}" y1="{top - 8}" x2="{x:.2f}" y2="{height - bottom}" '
            f'stroke="{COLORS["grid"] if tick else COLORS["gray"]}" '
            f'stroke-width="{1 if tick else 1.4}"/>'
        )
        parts.append(
            f'<text x="{x:.2f}" y="{top - 14}" text-anchor="middle" '
            f'font-size="10" fill="{COLORS["gray"]}">{tick:+.1f}</text>'
        )
    for index, item in enumerate(items):
        y = top + index * row_h + row_h / 2
        contribution = float(item["contribution"])
        bar_w = abs(sx(contribution) - zero_x)
        if bar_w < 1.5:
            bar_w = 1.5
        x = zero_x if contribution >= 0 else zero_x - bar_w
        color = COLORS["teal"] if contribution >= 0 else COLORS["red"]
        label = item["label"]
        value_text = item.get("value_text") or f"{float(item.get('value', 0)):.3f}"
        parts.append(
            f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" '
            f'font-size="11" fill="{COLORS["dark"]}">{esc(label)}</text>'
        )
        parts.append(
            f'<rect x="{x:.2f}" y="{y - 8:.2f}" width="{bar_w:.2f}" height="16" '
            f'rx="2" fill="{color}"><title>{esc(label)}: {esc(value_text)}; '
            f'вклад {contribution:+.4f} logit</title></rect>'
        )
        if contribution >= 0:
            parts.append(
                f'<text x="{x + bar_w + 6:.2f}" y="{y + 4:.2f}" '
                f'font-size="10" fill="{COLORS["dark"]}">{contribution:+.4f}</text>'
            )
        else:
            parts.append(
                f'<text x="{x - 6:.2f}" y="{y + 4:.2f}" text-anchor="end" '
                f'font-size="10" fill="{COLORS["dark"]}">{contribution:+.4f}</text>'
            )
    parts.append("</svg>")
    return "".join(parts)


def svg_perf_chart(fresh):
    width, height = 880, 390
    left, right, top, bottom = 62, 24, 24, 64
    x_min, x_max = 1, len(fresh)
    y_min, y_max = 0.0, 420.0

    def sx(index):
        return left + (index - x_min) / (x_max - x_min) * (width - left - right)

    def sy(value):
        return top + (y_max - float(value)) / (y_max - y_min) * (height - top - bottom)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" '
        'aria-label="Время сетки, предварительного результата и полного HTTP-ответа для 30 свежих фото">'
    ]
    for tick in [0, 50, 100, 150, 200, 250, 300, 350, 400]:
        y = sy(tick)
        parts.append(
            f'<line x1="{left}" y1="{y:.2f}" x2="{width - right}" y2="{y:.2f}" '
            f'stroke="{COLORS["grid"]}" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{left - 10}" y="{y + 4:.2f}" text-anchor="end" '
            f'font-size="11" fill="{COLORS["gray"]}">{tick}</text>'
        )
    axis_y = height - bottom
    parts.append(
        f'<line x1="{left}" y1="{axis_y}" x2="{width - right}" y2="{axis_y}" '
        f'stroke="{COLORS["dark"]}" stroke-width="1.2"/>'
    )
    for rec in fresh:
        index = int(rec["index"])
        x = sx(index)
        if index in {1, 5, 10, 15, 20, 25, 30}:
            parts.append(
                f'<text x="{x:.2f}" y="{axis_y + 18}" text-anchor="middle" '
                f'font-size="10" fill="{COLORS["gray"]}">{index}</text>'
            )
    parts.append(
        f'<text x="{(left + width - right) / 2:.1f}" y="{height - 16}" '
        f'text-anchor="middle" font-size="12" fill="{COLORS["dark"]}">'
        'Номер свежего фото (WhatsApp, 1–30)</text>'
    )
    parts.append(
        f'<text x="16" y="{top + (height - top - bottom) / 2:.1f}" '
        f'text-anchor="middle" font-size="12" fill="{COLORS["dark"]}" '
        f'transform="rotate(-90 16 {top + (height - top - bottom) / 2:.1f})">'
        'Время, мс</text>'
    )
    limit_y = sy(400)
    parts.append(
        f'<line x1="{left}" y1="{limit_y:.2f}" x2="{width - right}" y2="{limit_y:.2f}" '
        f'stroke="{COLORS["red"]}" stroke-width="2" stroke-dasharray="7 5"/>'
    )
    parts.append(
        f'<text x="{width - right - 4}" y="{limit_y - 8}" text-anchor="end" '
        f'font-size="11" font-weight="600" fill="{COLORS["red"]}">лимит 400 мс</text>'
    )
    series = [
        ("grid_ms", COLORS["blue"], "Сетка (geometry_s)"),
        ("prelim_ms", COLORS["green"], "Предварительный результат (first_elapsed_ms)"),
        ("http_ms", COLORS["orange"], "Полный HTTP до complete"),
    ]
    for key, color, label in series:
        coords = " ".join(f"{sx(int(r['index'])):.2f},{sy(r[key]):.2f}" for r in fresh)
        parts.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.2" '
            f'stroke-linejoin="round" stroke-linecap="round" points="{coords}"/>'
        )
        for r in fresh:
            cx, cy = sx(int(r["index"])), sy(r[key])
            parts.append(
                f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="2.8" fill="{color}" '
                f'stroke="white" stroke-width="0.9">'
                f'<title>Фото #{r["index"]}: {esc(label)} = {r[key]:.2f} мс</title>'
                f'</circle>'
            )
    parts.append("</svg>")
    return "".join(parts)


def legend_item(color, label, dashed=False, marker=False):
    style = "border-top: 3px dashed" if dashed else "border-top: 3px solid"
    marker_html = (
        f'<span class="legend-dot" style="background:{color}"></span>' if marker else ""
    )
    return (
        f'<div class="legend-item"><span class="legend-line" '
        f'style="{style} {color}"></span>{marker_html}<span>{esc(label)}</span></div>'
    )


def table(headers, rows, *, cls="", column_classes=None):
    colgroup = ""
    if column_classes:
        colgroup = "<colgroup>" + "".join(f'<col class="{c}">' for c in column_classes) + "</colgroup>"
    head = "".join(f"<th>{esc(h)}</th>" for h in headers)
    body = []
    for row in rows:
        if isinstance(row, dict):
            cells = row["cells"]
            attrs = row.get("attrs", "")
            row_cls = row.get("cls", "")
            body.append(
                f'<tr class="{row_cls}" {attrs}>'
                + "".join(f"<td>{cell}</td>" for cell in cells)
                + "</tr>"
            )
        else:
            body.append("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>")
    return (
        f'<div class="table-wrap {cls}"><table>{colgroup}'
        f"<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"
    )


def main():
    model = load_json(MODEL_PATH)
    replay = load_json(REPLAY_PATH)
    fresh1 = load_json(FRESH1_PATH)
    fresh2 = load_json(FRESH2_PATH)
    top3 = load_json(TOP3_PATH)

    features = model["features"]
    assert len(features) == 37
    assert len(model["weights"]) == 37
    assert len(fresh1) == len(fresh2) == 30
    assert len(replay["off"]) == len(replay["on"]) == 1190

    metrics = model["metrics"]
    ranker_cv = metrics["ranker_cv"]
    baseline_cv = metrics["heuristic_baseline_cv"]
    full_fit = metrics["full_fit_on_human"]
    easy_full = metrics["easy_negatives_full_fit"]
    training = model["training"]

    off, on = replay["off"], replay["on"]
    off_filled = sum(1 for row in off if row.get("name"))
    on_filled = sum(1 for row in on if row.get("name"))
    changed = []
    lost = []
    new = []
    replaced = []
    unchanged = 0
    both_empty = 0
    for index, (before, after) in enumerate(zip(off, on)):
        if before.get("name") != after.get("name") or before.get("cid") != after.get("cid"):
            changed.append((index, before, after))
            if before.get("name") and not after.get("name"):
                lost.append((index, before, after))
            elif not before.get("name") and after.get("name"):
                new.append((index, before, after))
            elif before.get("name") and after.get("name"):
                replaced.append((index, before, after))
        elif before.get("name"):
            unchanged += 1
        else:
            both_empty += 1
    assert len(changed) == len(replaced) + len(lost) + len(new)
    assert len(changed) == 203
    assert (len(replaced), len(lost), len(new)) == (192, 10, 1)
    assert (unchanged, both_empty) == (788, 199)

    method_off = Counter(row["method"] for row in off if row.get("name"))
    method_on = Counter(row["method"] for row in on if row.get("name"))
    documentary_on = sum(1 for row in on if row.get("documentary_analog"))
    documentary_off = sum(1 for row in off if row.get("documentary_analog"))

    replay_jobs = int(replay["jobs"])
    off_job_ms = float(sum(replay["off_job_ms"]) / len(replay["off_job_ms"]))
    on_job_ms = float(sum(replay["on_job_ms"]) / len(replay["on_job_ms"]))

    def stats(fresh):
        http = [float(r["http_ms"]) for r in fresh]
        grid = [float(r["grid_ms"]) for r in fresh]
        prelim = [float(r["prelim_ms"]) for r in fresh]
        return {
            "http_mean": sum(http) / len(http),
            "http_max": max(http),
            "http_max_index": int(fresh[http.index(max(http))]["index"]),
            "grid_mean": sum(grid) / len(grid),
            "grid_max": max(grid),
            "grid_max_index": int(fresh[grid.index(max(grid))]["index"]),
            "prelim_mean": sum(prelim) / len(prelim),
            "prelim_max": max(prelim),
            "prelim_max_index": int(fresh[prelim.index(max(prelim))]["index"]),
            "prelim_min": min(prelim),
            "complete": sum(1 for r in fresh if r.get("status") == "complete"),
            "consistent": sum(1 for r in fresh if r.get("validation") == "consistent"),
        }

    stats1, stats2 = stats(fresh1), stats(fresh2)
    assert stats1["complete"] == stats2["complete"] == 30
    assert stats2["http_max"] <= 400 and stats1["http_max"] <= 400

    # ---------- CV metrics table ----------
    metric_rows = []
    metric_specs = [
        ("Порог", "threshold", None),
        ("AUC", "auc", 4),
        ("LogLoss", "logloss", 4),
        ("Brier", "brier", 4),
        ("ECE", "ece", 4),
        ("Precision", "precision", 4),
        ("Recall", "recall", 4),
        ("F1", "f1", 4),
    ]
    for label, key, digits in metric_specs:
        if digits is None:
            vals = [f"{ranker_cv[key]:.2f}", f"{baseline_cv[key]:.2f}", f"{full_fit[key]:.2f}"]
        else:
            vals = [f"{ranker_cv[key]:.{digits}f}", f"{baseline_cv[key]:.{digits}f}", f"{full_fit[key]:.{digits}f}"]
        metric_rows.append([esc(label), f"<strong>{vals[0]}</strong>", vals[1], vals[2]])
    metric_rows.append([
        "TP / FP / FN / TN",
        f"<strong>{ranker_cv['tp']} / {ranker_cv['fp']} / {ranker_cv['fn']} / {ranker_cv['tn']}</strong>",
        f"{baseline_cv['tp']} / {baseline_cv['fp']} / {baseline_cv['fn']} / {baseline_cv['tn']}",
        f"{full_fit['tp']} / {full_fit['fp']} / {full_fit['fn']} / {full_fit['tn']}",
    ])
    metrics_table = table(
        ["Метрика", "Ранжировщик · 5-fold OOF", "Эвристика · 5-fold OOF", "Full-fit (оптимистично, не для валидации)"],
        metric_rows,
        cls="metrics-table",
    )

    # ---------- Threshold table ----------
    curve = metrics["threshold_curve_cv"]
    threshold_rows = []
    for key in sorted(curve, key=float):
        item = curve[key]
        selected = abs(float(key) - 0.30) < 1e-9
        row = {
            "cells": [
                ("<strong>0.30 · выбран</strong>" if selected else f"{float(key):.2f}"),
                f"{item['precision']:.4f}",
                f"{item['recall']:.4f}",
                f"{item['f1']:.4f}",
                f"{item['tp']} / {item['fp']} / {item['fn']} / {item['tn']}",
            ],
            "cls": "selected-row" if selected else "",
        }
        threshold_rows.append(row)
    threshold_table = table(
        ["Порог", "Precision", "Recall", "F1", "TP / FP / FN / TN"],
        threshold_rows,
        cls="compact",
    )

    # ---------- Weight chart / feature table ----------
    nonzero_count = sum(1 for key in features if abs(float(model["weights"][key])) > 1e-9)
    bounded = training["bounded_signs"]
    fixed_zero = set(bounded["zero"])
    non_positive = set(bounded["non_positive"])
    non_negative = set(bounded["non_negative"])
    feature_rows = []
    for feature in features:
        weight = float(model["weights"][feature])
        if feature in fixed_zero:
            rule = "= 0 · зафиксирован"
            rule_cls = "badge-zero"
        elif feature in non_positive:
            rule = "≤ 0 · штраф/конфликт"
            rule_cls = "badge-negative"
        elif feature in non_negative:
            rule = "≥ 0 · доказательство"
            rule_cls = "badge-positive"
        else:
            rule = "—"
            rule_cls = ""
        weight_text = "0" if abs(weight) < 1e-12 else f"{weight:+.6f}"
        feature_rows.append([
            f"<code>{esc(feature)}</code>",
            esc(model["feature_labels"].get(feature, feature)),
            f"<span class='num'>{weight_text}</span>",
            f"<span class='badge {rule_cls}'>{esc(rule)}</span>",
        ])
    feature_table = table(
        ["Ключ признака", "Расшифровка", "Вес", "Ограничение"],
        feature_rows,
        cls="compact feature-table",
    )

    # ---------- Top-3 and contribution charts ----------
    case0 = top3["cases"][0]
    case1 = top3["cases"][1]
    top3_rows = []
    for position, candidate in enumerate(case0["candidates"], 1):
        top3_rows.append([
            str(position),
            f"<strong>{esc(candidate['name'])}</strong>",
            f"<strong>{fmt_prob(candidate['analog_probability'])}</strong>",
            fmt_num(candidate["score"]),
            f"{esc(candidate['stock_quantity'])} {esc(candidate['unit'])}",
            esc(candidate["reasons"][0] if candidate.get("reasons") else "—"),
        ])
    top3_table = table(
        ["#", "Кандидат 1С", "Вероятность", "Прежний score", "Остаток / ед.", "Строка объяснения"],
        top3_rows,
        cls="compact",
    )
    top1 = case0["candidates"][0]
    contrib_table_0 = table(
        ["Признак", "Значение", "Вклад в logit"],
        [
            [esc(item["label"]), esc(item.get("value_text", "")), f'<span class="num">{float(item["contribution"]):+.4f}</span>']
            for item in sorted(top1["contributions"], key=lambda item: float(item["contribution"]), reverse=True)
        ],
        cls="compact",
    )
    conflict_example = case1["candidates"][0]
    contrib_table_1 = table(
        ["Признак", "Значение", "Вклад в logit"],
        [
            [esc(item["label"]), esc(item.get("value_text", "")), f'<span class="num">{float(item["contribution"]):+.4f}</span>']
            for item in sorted(conflict_example["contributions"], key=lambda item: float(item["contribution"]), reverse=True)
        ],
        cls="compact",
    )

    # ---------- Replay examples ----------
    by_index = {index: pair for index, pair in enumerate(zip(off, on))}

    improvement_specs = [
        (386, "Короткая резьба Ø25 → компрессионная муфта 25×1″; связь сохранена, выбран более каноничный вариант с остатком 102 шт. вместо 16 шт."),
        (387, "Короткая резьба Ø32 → компрессионная муфта VALFEX 32×1 с внутренней резьбой; вместо разъёмной PPR-муфты."),
        (381, "Переходник ППР 32–25 → канонический «Муфта переходник вн.-вн. 32-25 (серый) Valfex»; высокая вероятность 99.95%."),
        (831, "Полотно для электролобзика 75×2,5 мм (3 шт.) → Matrix T101B по дереву; устранено прежнее ошибочное полотно для ножовки."),
        (832, "Полотно для электролобзика T118A (металл) → Matrix HSS 50×1,2 мм; вместо полотна для ножовки."),
        (442, "Гипсовая штукатурка «Ротбанд» → каноническое «Штукатурка \"Ротбанд\", 30 кг» (100%); прежний KNAUF также был аналогом."),
        (823, "Ортофосфорная кислота ZUBR 30 мл → каноническое «ЗУБР Орто-Фосфорная кислота, 30 мл, активный флюс (55490-030)» (100%)."),
    ]
    improvement_rows = []
    for index, note in improvement_specs:
        before, after = by_index[index]
        prob = row_probability(after)
        improvement_rows.append([
            f"<code>{index}</code>",
            f"<strong>{esc(before['a'])}</strong><div class='muted'>qty {esc(before['q'])}</div>",
            f"<span class='before'>{esc(before['name'] or '—')}</span>",
            f"<strong>{esc(after['name'] or '—')}</strong>",
            f"<span class='prob'>{fmt_prob(prob)}</span>",
            esc(note),
        ])
    improvement_table = table(
        ["idx", "Строка чека", "Было (OFF)", "Стало (ON)", "Вероятность", "Комментарий"],
        improvement_rows,
        cls="examples",
    )

    removal_rows = []
    removal_notes = {
        425: "Зимний костюм больше не сопоставляется с летним.",
        426: "Зимний костюм больше не сопоставляется с летним.",
        427: "Зимний костюм больше не сопоставляется с летним.",
        663: "Зимний костюм больше не сопоставляется с летним.",
        1017: "Зимний костюм больше не сопоставляется с летним.",
        1018: "Зимний костюм больше не сопоставляется с летним.",
        666: "Усиленный одноболтовый металлический хомут 44–47 W1 больше не сопоставляется с пластиковыми многоразовыми хомутами.",
        692: "Усиленный одноболтовый металлический хомут 44–47 W1 больше не сопоставляется с пластиковыми многоразовыми хомутами.",
        191: "Сантехнический металлический хомут 2″ 59–66 снят как неподтверждённый аналог (ранее PCA002 63MM*2′).",
        886: "Коронка по металлу Ø55 больше не сопоставляется с алмазной коронкой по стеклу и керамической плитке.",
    }
    for index, before, after in lost:
        removal_rows.append([
            f"<code>{index}</code>",
            f"<strong>{esc(before['a'])}</strong><div class='muted'>qty {esc(before['q'])}</div>",
            f"<span class='before'>{esc(before['name'] or '—')}</span>",
            f"<span class='muted'>{esc(before['method'] or '—')} · score {fmt_num(before['score'])}</span>",
            esc(removal_notes.get(index, "Кандидат снят после ранжирования/проверки безопасности.")),
        ])
    removal_table = table(
        ["idx", "Строка чека", "Снятый кандидат (OFF)", "Метод / score", "Почему это безопаснее"],
        removal_rows,
        cls="examples",
    )

    limitation_specs = [
        (156, "Высокая вероятность при неполном запросе: «Рик Муфта По/зход-» → «Муфта 150» (98%). Модель опирается на подстроку «муфта»; контекст и размер не подтверждены — нужна проверка оператора."),
        (539, "«Наждачная бумага 115 мм #120» → лепестковый круг ЗУБР 150 мм P60 (43%, выше порога 0.30). Есть unit_conflict и расхождение типа/зернистости/размера: конфликт снижает вес, но не всегда запрещает кандидата."),
        (201, "Новое заполнение «Втулка для тачки 020» → колесо 3.25/3.00-8 для тачки (83%) с type_conflict. Назначение и сходство строк перевесили штраф; это кандидат для проверки, а не автоматическое подтверждение."),
    ]
    limitation_rows = []
    for index, note in limitation_specs:
        before, after = by_index[index]
        prob = row_probability(after)
        limitation_rows.append([
            f"<code>{index}</code>",
            f"<strong>{esc(before['a'])}</strong><div class='muted'>qty {esc(before['q'])}</div>",
            f"<span class='before'>{esc(before['name'] or '—')}</span>",
            f"<strong>{esc(after['name'] or '—')}</strong> <span class='prob'>{fmt_prob(prob)}</span>",
            esc(note),
        ])
    limitation_table = table(
        ["idx", "Строка чека", "Было (OFF)", "Стало (ON)", "Ограничение / что проверять"],
        limitation_rows,
        cls="examples",
    )

    # Method table for replay
    methods = sorted(set(method_off) | set(method_on), key=lambda m: (-method_on.get(m, 0), m))
    method_rows = [
        [f"<code>{esc(method)}</code>", str(method_off.get(method, 0)), str(method_on.get(method, 0)),
         f"{method_on.get(method, 0) - method_off.get(method, 0):+d}"]
        for method in methods
    ]
    method_table = table(
        ["Метод заполнения", "OFF, строк", "ON, строк", "Δ"],
        method_rows,
        cls="compact",
    )

    # All changed rows table (searchable)
    changed_rows = []
    for index, before, after in changed:
        if before.get("name") and not after.get("name"):
            status = "Удалено"
            status_cls = "status-removed"
        elif not before.get("name") and after.get("name"):
            status = "Новое"
            status_cls = "status-new"
        else:
            status = "Заменено"
            status_cls = "status-replaced"
        prob = row_probability(after)
        changed_rows.append({
            "cells": [
                f"<code>{index}</code>",
                f"<span class='badge {status_cls}'>{status}</span>",
                esc(before["a"] or ""),
                f"<span class='before'>{esc(before.get('name') or '—')}</span>",
                f"<strong>{esc(after.get('name') or '—')}</strong>",
                fmt_prob(prob),
                esc(after.get("method") or "—"),
            ],
            "attrs": f"data-search=\"{esc((str(index) + ' ' + (before['a'] or '') + ' ' + (before.get('name') or '') + ' ' + (after.get('name') or '') + ' ' + status).lower())}\"",
        })
    changed_table = table(
        ["idx", "Статус", "Строка чека", "OFF", "ON", "Вероятность", "Метод ON"],
        changed_rows,
        cls="compact changed-table",
    )

    # ---------- Fresh timing table ----------
    fresh1_by_index = {int(r["index"]): r for r in fresh1}
    fresh2_sorted = sorted(fresh2, key=lambda r: int(r["index"]))
    timing_rows = []
    for rec in fresh2_sorted:
        idx = int(rec["index"])
        first = fresh1_by_index.get(idx, {})
        timing_rows.append({
            "cells": [
                str(idx),
                f"<span class='filename'>{esc(rec['filename'])}</span>",
                f"{rec['product_rows']} / {rec['rows']}",
                f"<span class='num'>{float(rec['grid_ms']):.2f}</span>",
                f"<span class='num'>{float(rec['prelim_ms']):.2f}</span>",
                f"<span class='num'>{float(rec['http_ms']):.2f}</span>",
                f"<span class='num muted'>{float(first.get('http_ms', 0)):.2f}</span>",
                f"<span class='badge badge-ok'>{esc(rec['status'])}</span>",
                esc(rec.get("validation") or "—"),
            ],
            "attrs": f'data-search="{esc((str(idx) + " " + rec["filename"]).lower())}"',
        })
    timing_table = table(
        [
            "#", "Фото", "Товар. / всего строк", "Сетка, мс", "Предв. результат, мс",
            "Полный HTTP, мс (проход 2)", "HTTP, мс (проход 1)", "Статус", "Сверка сумм",
        ],
        timing_rows,
        cls="compact timing-table",
    )

    # Curated caveats in Russian (the model JSON stores the same caveats in English).
    caveat_texts = [
        "Слабая разметка: 178 человеческих пар взяты из одной выборки ревью по одному кандидату (146 положительных, 32 отрицательных).",
        "Метрики полного fit на 178 парах оптимистичны: это обучение и оценка на одних и тех же данных; для вывода использовать только 5-fold OOF.",
        "На 240 синтетических «лёгких» негативах full-fit не пропускает ни одного (0/240, max 0.2499, mean 0.0668), но на OOF один из них проходит порог — это ещё одна причина сохранять обязательную проверку оператора.",
        "Остаток и сервисность — жёсткие фильтры до скоринга, а не признаки сходства; документальные аналоги всегда остаются requires_review=True, модель никогда не подтверждает соответствие автоматически.",
        "Модель обучена на локальном снимке каталога 1С (3563 карточки в проверке live top-3, 2026-11-11T13:41:04Z); после изменения каталога или разметки нужно переобучение.",
        "Порог 0.30 и монотонные штрафы не являются логическим запретом: конфликт типа/единицы может быть перевешен сильным совпадением назначения или строки, поэтому проверка оператора обязательна.",
    ]
    caveat_items = "".join(f"<li>{esc(text)}</li>" for text in caveat_texts)

    # Build HTML
    css = """
:root {
  --bg:#f4f7fb; --card:#ffffff; --ink:#15263a; --muted:#5b6b7d;
  --line:#dce5ef; --soft:#eef4fa; --blue:#2563eb; --green:#16a34a;
  --teal:#0f766e; --orange:#d97706; --red:#b91c1c; --violet:#6d28d9;
}
* { box-sizing:border-box; }
body { margin:0; background:var(--bg); color:var(--ink);
  font:14px/1.55 "Segoe UI", system-ui, -apple-system, Arial, sans-serif; }
main { max-width:1280px; margin:0 auto; padding:28px 24px 54px; }
h1 { font-size:30px; line-height:1.2; margin:0 0 8px; letter-spacing:-0.02em; }
h2 { font-size:22px; margin:34px 0 14px; padding-bottom:8px; border-bottom:2px solid var(--line); }
h3 { font-size:17px; margin:22px 0 10px; }
p { margin:8px 0; }
a { color:var(--blue); }
code { font:12px/1.4 Consolas, "Cascadia Mono", monospace; background:#eef2f7;
  padding:1px 5px; border-radius:4px; }
.subtitle { color:var(--muted); font-size:15px; max-width:1000px; }
.meta { color:var(--muted); font-size:12px; margin-top:10px; }
.cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(175px,1fr)); gap:12px; margin:20px 0 6px; }
.card { background:var(--card); border:1px solid var(--line); border-radius:12px;
  padding:14px 16px; box-shadow:0 1px 2px rgba(15,23,42,.04); }
.card .value { font-size:23px; font-weight:700; letter-spacing:-.02em; }
.card .label { color:var(--muted); font-size:12px; margin-top:2px; }
.card.good { border-color:#b7e4c7; background:#f5fcf7; }
.card.warn { border-color:#f3d19e; background:#fffaf0; }
section { background:var(--card); border:1px solid var(--line); border-radius:14px;
  padding:20px 22px; margin:18px 0; box-shadow:0 1px 3px rgba(15,23,42,.035); }
section > h2:first-child { margin-top:0; }
.grid-2 { display:grid; grid-template-columns:1.15fr .85fr; gap:20px; align-items:start; }
@media (max-width:980px) { .grid-2 { grid-template-columns:1fr; } }
.note { background:var(--soft); border-left:4px solid var(--blue); padding:11px 14px;
  border-radius:8px; margin:12px 0; }
.note.warn { background:#fff8e8; border-left-color:var(--orange); }
.note.safe { background:#f3fbf6; border-left-color:var(--green); }
.note.danger { background:#fff3f3; border-left-color:var(--red); }
ul, ol { margin:8px 0; padding-left:22px; }
li { margin:4px 0; }
.chart-row { display:flex; gap:22px; align-items:flex-start; flex-wrap:wrap; margin:12px 0 6px; }
.chart-wrap { flex:1 1 560px; min-width:320px; background:#fff; border:1px solid var(--line);
  border-radius:10px; padding:8px; }
.chart-wrap svg { display:block; width:100%; height:auto; }
.legend { flex:0 1 300px; background:var(--soft); border:1px solid var(--line);
  border-radius:10px; padding:12px 14px; font-size:12px; }
.legend h4 { margin:0 0 8px; font-size:13px; }
.legend-item { display:flex; align-items:center; gap:8px; margin:6px 0; }
.legend-line { display:inline-block; width:28px; height:0; flex:0 0 28px; }
.legend-dot { display:inline-block; width:9px; height:9px; border-radius:50%; margin-left:-20px; }
.legend .small { color:var(--muted); margin-top:10px; }
figure { margin:12px 0; }
figcaption { color:var(--muted); font-size:12px; margin-top:6px; }
.table-wrap { overflow:auto; margin:12px 0; border:1px solid var(--line); border-radius:10px; }
table { border-collapse:collapse; width:100%; font-size:12.5px; }
th { background:#eaf2fb; color:#17324d; text-align:left; font-weight:650;
  padding:9px 10px; border-bottom:1px solid var(--line); white-space:nowrap; }
td { padding:8px 10px; border-bottom:1px solid #edf2f7; vertical-align:top; }
tbody tr:last-child td { border-bottom:0; }
tbody tr:hover { background:#f8fbff; }
.table-wrap.compact table { font-size:12px; }
.table-wrap.examples td { min-width:120px; }
.table-wrap.examples td:nth-child(2) { min-width:180px; }
.table-wrap.examples td:nth-child(3), .table-wrap.examples td:nth-child(4) { min-width:220px; }
.table-wrap.feature-table td:nth-child(2) { min-width:260px; }
.table-wrap.changed-table { max-height:520px; }
.table-wrap.changed-table td { min-width:130px; }
.table-wrap.changed-table td:nth-child(3), .table-wrap.changed-table td:nth-child(4),
.table-wrap.changed-table td:nth-child(5) { min-width:260px; }
.table-wrap.timing-table { max-height:620px; }
.table-wrap.timing-table td { white-space:nowrap; }
.filename { font-size:11.5px; white-space:nowrap; }
.selected-row td { background:#fff8db; }
.muted { color:var(--muted); font-size:11.5px; }
.before { color:#6b7280; }
.prob { color:var(--teal); font-weight:650; white-space:nowrap; }
.num { font-variant-numeric:tabular-nums; font-family:Consolas, "Cascadia Mono", monospace; }
.badge { display:inline-block; padding:2px 7px; border-radius:999px; font-size:11px;
  font-weight:600; white-space:nowrap; }
.badge-zero { background:#eef1f5; color:#475569; }
.badge-negative { background:#fdecec; color:#991b1b; }
.badge-positive { background:#e8f7ef; color:#166534; }
.badge-ok { background:#e8f7ef; color:#166534; }
.status-replaced { background:#fff1df; color:#9a4a00; }
.status-removed { background:#fdecec; color:#991b1b; }
.status-new { background:#e6f4f1; color:#0f5d56; }
.toolbar { display:flex; gap:10px; align-items:center; margin:10px 0; flex-wrap:wrap; }
.toolbar input { padding:8px 10px; border:1px solid #b8c7d8; border-radius:8px;
  min-width:260px; font:inherit; }
.count { color:var(--muted); font-size:12px; }
details { margin:12px 0; }
summary { cursor:pointer; font-weight:650; color:#17406a; padding:6px 0; }
.footer { color:var(--muted); font-size:12px; margin-top:26px; text-align:center; }
.pill { display:inline-block; background:#eaf2fb; color:#17406a; border-radius:999px;
  padding:2px 9px; font-size:11.5px; margin:2px 4px 2px 0; }
"""

    js = """
function filterTable(inputId, tableSelector, countId) {
  const q = (document.getElementById(inputId).value || '').toLowerCase().trim();
  const rows = document.querySelectorAll(tableSelector + ' tbody tr');
  let shown = 0;
  rows.forEach(function (row) {
    const hay = row.getAttribute('data-search') || row.textContent.toLowerCase();
    const ok = !q || hay.indexOf(q) !== -1;
    row.hidden = !ok;
    if (ok) shown++;
  });
  document.getElementById(countId).textContent = shown + ' из ' + rows.length;
}
"""
    charts_html = f"""
<section id="quality">
  <h2>1. Качество ранжировщика (5-fold out-of-fold)</h2>
  <p>Обученная модель — монотонно ограниченная L2-логистическая регрессия
  <code>analog_logreg_v1</code> на 37 признаках в диапазоне [0, 1]. Порог решения — <strong>0.30</strong>,
  кривая порогов сохранена в <code>App/invoicing/analog_ranker.json</code>. Все метрики ниже — честные
  out-of-fold предсказания на 178 размеченных человеком парах (146 положительных, 32 отрицательных).</p>
  <div class="cards">
    <div class="card"><div class="value">{ranker_cv['auc']:.4f}</div><div class="label">AUC ранжировщика (OOF) против {baseline_cv['auc']:.4f} у эвристики</div></div>
    <div class="card"><div class="value">{ranker_cv['f1']:.4f}</div><div class="label">F1 при пороге 0.30 против {baseline_cv['f1']:.4f} у эвристики</div></div>
    <div class="card"><div class="value">{ranker_cv['recall']*100:.1f}%</div><div class="label">Recall (полнота) против {baseline_cv['recall']*100:.1f}% у эвристики</div></div>
    <div class="card"><div class="value">{ranker_cv['precision']*100:.1f}%</div><div class="label">Precision (точность) против {baseline_cv['precision']*100:.1f}% у эвристики</div></div>
  </div>
  {metrics_table}
  <p class="muted">Full-fit приведён только для диагностики: он обучен и посчитан на тех же 178 парах и завышен.
  Синтетические «лёгкие» негативы: {easy_full['count']} пар, full-fit — {easy_full['pass_threshold']} проходят порог,
  максимум {easy_full['max_probability']:.4f}, среднее {easy_full['mean_probability']:.4f};
  на OOF порог проходит {metrics['easy_negative_oof_pass_threshold']} такая пара.</p>

  <h3>Кривая выбора порога</h3>
  <figure>
    <div class="chart-row">
      <div class="chart-wrap">{svg_threshold_chart(metrics)}</div>
      <div class="legend">
        <h4>Легенда графика</h4>
        {legend_item(COLORS['blue'], 'Precision (точность) — синяя сплошная линия', marker=True)}
        {legend_item(COLORS['green'], 'Recall (полнота) — зелёная сплошная линия', marker=True)}
        {legend_item(COLORS['orange'], 'F1-мера — оранжевая сплошная линия', marker=True)}
        {legend_item(COLORS['gray'], 'Выбранный порог 0.30 — серая пунктирная вертикаль', dashed=True)}
        <div class="small">Все значения — 5-fold OOF на 178 человеческих парах. Точки на линиях соответствуют порогам 0.20–0.70 с шагом 0.05; подсказки при наведении содержат точные значения.</div>
      </div>
    </div>
    <figcaption>При пороге 0.30: Precision {ranker_cv['precision']:.4f}, Recall {ranker_cv['recall']:.4f},
    F1 {ranker_cv['f1']:.4f}; матрица ошибок TP {ranker_cv['tp']}, FP {ranker_cv['fp']},
    FN {ranker_cv['fn']}, TN {ranker_cv['tn']}.</figcaption>
  </figure>
  <details>
    <summary>Полная таблица порогов 0.20–0.70</summary>
    {threshold_table}
  </details>
  <div class="note warn"><strong>Ограничения обучения.</strong> 178 пар взяты из одной выборки ревью по одному кандидату;
  полный список ограничений и причин сохранять проверку оператора:
  <ul>{caveat_items}</ul></div>
</section>

<section id="explain">
  <h2>2. Веса признаков и объяснимость top-3</h2>
  <p>Схема содержит ровно <strong>37 признаков</strong> в [0, 1]. Два признака зафиксированы в нуле
  (<code>related_type</code>, <code>price_closeness</code>), штрафные признаки ограничены неположительными весами,
  остальные — неотрицательными. Остаток и сервисность карточки в признаки не входят: это жёсткие фильтры до скоринга.</p>
  <div class="cards">
    <div class="card"><div class="value">{len(features)}</div><div class="label">признаков в схеме [0, 1]</div></div>
    <div class="card"><div class="value">{nonzero_count}</div><div class="label">ненулевых весов после L2-обучения</div></div>
    <div class="card"><div class="value">{len(fixed_zero)}</div><div class="label">зафиксировано в нуле: {', '.join(sorted(fixed_zero))}</div></div>
    <div class="card"><div class="value">{training['human_pairs']}</div><div class="label">человеческих пар: {training['human_positive']} положительных / {training['human_negative']} отрицательных</div></div>
  </div>
  <h3>Ненулевые веса</h3>
  <figure>
    <div class="chart-row">
      <div class="chart-wrap">{svg_weight_chart(model)}</div>
      <div class="legend">
        <h4>Легенда графика</h4>
        {legend_item(COLORS['teal'], 'Положительный вес: признак повышает вероятность аналога')}
        {legend_item(COLORS['red'], 'Отрицательный вес: штраф/конфликт снижает вероятность')}
        {legend_item(COLORS['gray'], 'Серая вертикаль — ноль; шкала линейная')}
        <div class="small">Показаны все {nonzero_count} ненулевых веса; полный список 37 признаков — в таблице ниже.
        Самый крупный положительный вес у <code>char_ngram</code> (+14.0154), поэтому шкала растянута до +15.</div>
      </div>
    </div>
    <figcaption>Веса логистической регрессии в исходном масштабе признаков; вклад конкретного кандидата равен
    <code>weight × feature_value</code> и показан в логитах ниже.</figcaption>
  </figure>
  <details>
    <summary>Все 37 признаков, веса и ограничения</summary>
    {feature_table}
  </details>

  <h3>Живая проверка top-3: «Короткая Резьба Ø25»</h3>
  <p>Запрос из корпуса, количество 4; кандидаты отобраны с проверкой остатка. Ранжировщик вернул три
  документальных аналога с вероятностями 93.16%, 90.10% и 83.51%.</p>
  {top3_table}
  <figure>
    <div class="chart-row">
      <div class="chart-wrap">{svg_contribution_chart(top1['contributions'])}</div>
      <div class="legend">
        <h4>Легенда вкладов</h4>
        {legend_item(COLORS['teal'], 'За: положительный вклад в logit')}
        {legend_item(COLORS['red'], 'Против: отрицательный вклад в logit')}
        {legend_item(COLORS['gray'], 'Серая вертикаль — ноль')}
        <div class="small">Вклады — слагаемые логита до сигмоиды; сумма с intercept {float(model['intercept']):.4f} даёт вероятность. Наведите на столбец, чтобы увидеть значение признака.</div>
      </div>
    </div>
    <figcaption>Top-1: <strong>{esc(top1['name'])}</strong> — вероятность {fmt_prob(top1['analog_probability'])}.</figcaption>
  </figure>
  <h4>Детализация вкладов top-1</h4>
  {contrib_table_0}

  <h3>Конфликтующий кандидат: «Втулка для тачки 020»</h3>
  <p>Здесь видны и сильные доказательства назначения/строки, и штраф <code>type_conflict</code> — вероятность
  82.86% остаётся выше 0.30, но кандидат всё равно помечен как документальный аналог для проверки.</p>
  <figure>
    <div class="chart-row">
      <div class="chart-wrap">{svg_contribution_chart(conflict_example['contributions'])}</div>
      <div class="legend">
        <h4>Легенда вкладов</h4>
        {legend_item(COLORS['teal'], 'За: назначение, строки, числа')}
        {legend_item(COLORS['red'], 'Против: несовместимый тип товара')}
        {legend_item(COLORS['gray'], 'Серая вертикаль — ноль')}
        <div class="small">Кандидат: <strong>{esc(conflict_example['name'])}</strong>. Вероятность {fmt_prob(conflict_example['analog_probability'])}.</div>
      </div>
    </div>
    <figcaption>Назначение (+1.6933) и сходство названия (+1.5932) перевешивают штраф за тип (−1.0883).</figcaption>
  </figure>
  <h4>Детализация вкладов</h4>
  {contrib_table_1}
</section>
"""

    replay_html = f"""
<section id="replay">
  <h2>3. Сравнение до/после на корпусе 270 чеков</h2>
  <p>Офлайн-replay 270 заданий и 1190 строк с <code>INVOICE_ANALOG_RANKER=0</code> (OFF) и
  <code>INVOICE_ANALOG_RANKER=1</code> (ON). Заполнено строк: <strong>OFF {off_filled}</strong>,
  <strong>ON {on_filled}</strong> (разница −{off_filled - on_filled}: 10 снятий и 1 новое заполнение).
  Из 203 изменённых строк 192 заменены, 10 удалены, 1 новая; 788 совпали без изменений, 199 пусты в обоих режимах.</p>
  <div class="cards">
    <div class="card"><div class="value">{len(replaced)}</div><div class="label">заменено кандидатов (192)</div></div>
    <div class="card warn"><div class="value">{len(lost)}</div><div class="label">снято небезопасных/неподтверждённых аналогов</div></div>
    <div class="card good"><div class="value">{len(new)}</div><div class="label">новое заполнение (с оговоркой ниже)</div></div>
    <div class="card"><div class="value">{len(changed)}</div><div class="label">изменённых строк из 1190</div></div>
  </div>
  <div class="grid-2">
    <div>
      <h3>Заполнение по методам</h3>
      {method_table}
      <p class="muted">ON: documentary_analog=True у {documentary_on} строк против {documentary_off} в OFF.
      Документальные аналоги не подтверждаются автоматически и остаются на проверке оператора.</p>
    </div>
    <div class="note">
      <strong>Скорость офлайн-replay (не HTTP).</strong> Среднее время заполнения одного задания:
      {off_job_ms:.2f} мс в OFF и {on_job_ms:.2f} мс в ON (+{on_job_ms - off_job_ms:.2f} мс на ранжирование).
      Это только этап подбора/заполнения черновика; полный HTTP-путь на CPU измерен отдельно в разделе 4.
    </div>
  </div>

  <h3>Конкретные улучшения</h3>
  {improvement_table}

  <h3>Снятые небезопасные и неподтверждённые аналоги (все 10)</h3>
  <p>Жёсткие правила и ранжировщик убрали ложные пары, которые раньше заполнялись:</p>
  {removal_table}

  <h3>Ограничения и случаи для проверки оператором</h3>
  {limitation_table}
  <div class="note danger"><strong>Не все изменения — улучшения.</strong> Порог 0.30 и монотонные штрафы
  не являются логическим запретом: при сильном совпадении назначения/строки конфликт типа или единицы может
  быть перевешен. Поэтому <code>requires_review=True</code> и ручная проверка обязательны, а слабые/конфликтующие
  кандидаты нельзя считать подтверждёнными.</div>

  <details>
    <summary>Полный список 203 изменённых строк (поиск по запросу, названию, индексу)</summary>
    <div class="toolbar">
      <input id="changed-q" placeholder="Например: Костюм, 386, Ротбанд, Удалено">
      <span class="count" id="changed-count">203 из 203</span>
    </div>
    {changed_table}
  </details>
</section>
"""

    perf_html = f"""
<section id="performance">
  <h2>4. Производительность: 30 свежих фото WhatsApp через CPU web server</h2>
  <p>Измерение по реальному HTTP: <code>POST /api/jobs?filename=...&amp;fresh=true</code> и SSE
  <code>/api/jobs/{{id}}/events</code> до события <code>complete</code> на свежем процессе
  <code>App.web_server</code> (CPU, без кэша). Проведены два независимых прохода по 30 свежим фотографиям
  WhatsApp с прогревом 8 с; в каждом проходе все 30 заданий завершились <code>complete</code> и
  <code>validation=consistent</code>.</p>
  <div class="cards">
    <div class="card good"><div class="value">{stats2['http_max']:.2f} мс</div><div class="label">максимум полного HTTP, проход 2 (фото #{stats2['http_max_index']})</div></div>
    <div class="card good"><div class="value">{stats1['http_max']:.2f} мс</div><div class="label">максимум полного HTTP, проход 1 (фото #{stats1['http_max_index']})</div></div>
    <div class="card"><div class="value">{stats2['http_mean']:.2f} мс</div><div class="label">среднее полного HTTP, проход 2</div></div>
    <div class="card"><div class="value">{stats2['grid_max']:.2f} мс</div><div class="label">максимум сетки, проход 2 (среднее {stats2['grid_mean']:.2f} мс)</div></div>
    <div class="card"><div class="value">{stats2['prelim_max']:.2f} мс</div><div class="label">максимум предварительного результата, проход 2</div></div>
    <div class="card good"><div class="value">≤ 400 мс</div><div class="label">30/30 фото в обоих проходах; цель выполнена</div></div>
  </div>
  <div class="note">
    <strong>Что именно измеряется.</strong> <code>http_ms</code> — от отправки POST до получения терминального
    SSE-события <code>complete</code> (полный результат, включая сетку, OCR, проверку сумм и сборку).
    <code>grid_ms</code> — <code>timings.geometry_s × 1000</code> (этап сетки).
    <code>prelim_ms</code> — <code>e4_adaptive.first_elapsed_ms</code> (первый предварительный результат).
    Это разные метрики; значения по каждому фото приведены отдельно в таблице ниже.
  </div>
  <table class="summary-table compact">
    <thead><tr><th>Проход</th><th>Полный HTTP, mean / max, мс</th><th>Сетка, mean / max, мс</th><th>Предв. результат, mean / диапазон, мс</th><th>Статус</th></tr></thead>
    <tbody>
      <tr><td>Проход 1 (полный свежий)</td><td>{stats1['http_mean']:.2f} / {stats1['http_max']:.2f}</td>
      <td>{stats1['grid_mean']:.2f} / {stats1['grid_max']:.2f}</td>
      <td>{stats1['prelim_mean']:.2f} / {stats1['prelim_min']:.2f}–{stats1['prelim_max']:.2f}</td>
      <td>{stats1['complete']}/30 complete, {stats1['consistent']}/30 consistent</td></tr>
      <tr><td>Проход 2 (финальная таблица)</td><td>{stats2['http_mean']:.2f} / {stats2['http_max']:.2f}</td>
      <td>{stats2['grid_mean']:.2f} / {stats2['grid_max']:.2f}</td>
      <td>{stats2['prelim_mean']:.2f} / {stats2['prelim_min']:.2f}–{stats2['prelim_max']:.2f}</td>
      <td>{stats2['complete']}/30 complete, {stats2['consistent']}/30 consistent</td></tr>
    </tbody>
  </table>
  <figure>
    <div class="chart-row">
      <div class="chart-wrap">{svg_perf_chart(fresh2_sorted)}</div>
      <div class="legend">
        <h4>Легенда графика</h4>
        {legend_item(COLORS['blue'], 'Сетка (geometry_s), мс — синяя линия', marker=True)}
        {legend_item(COLORS['green'], 'Предварительный результат (first_elapsed_ms), мс — зелёная линия', marker=True)}
        {legend_item(COLORS['orange'], 'Полный HTTP до complete, мс — оранжевая линия', marker=True)}
        {legend_item(COLORS['red'], 'Лимит 400 мс — красная пунктирная горизонталь', dashed=True)}
        <div class="small">Показан проход 2 (30 фото). Все три метрики для каждого фото также перечислены в таблице ниже; проход 1 дал максимум {stats1['http_max']:.2f} мс.</div>
      </div>
    </div>
    <figcaption>Максимум полного HTTP в проходе 2 — {stats2['http_max']:.2f} мс (фото #{stats2['http_max_index']});
    максимум сетки — {stats2['grid_max']:.2f} мс; максимум предварительного результата — {stats2['prelim_max']:.2f} мс.
    Ни одно значение не превышает 400 мс.</figcaption>
  </figure>

  <h3>Все 30 свежих фото (проход 2; проход 1 — для сравнения)</h3>
  {timing_table}
  <div class="note safe">
    <strong>Итог по производительности.</strong> В обоих независимых проходах 30/30 свежих фото уложились в 400 мс
    end-to-end через реальный CPU web server. Худшие случаи: {stats2['http_max']:.2f} мс в проходе 2 (фото #{stats2['http_max_index']})
    и {stats1['http_max']:.2f} мс в проходе 1 (фото #{stats1['http_max_index']}); запас до лимита —
    {400 - stats2['http_max']:.2f} и {400 - stats1['http_max']:.2f} мс соответственно.
  </div>

  <h3>Что ускорено и как проверено</h3>
  <div class="grid-2">
    <div>
      <h4>Основные изменения</h4>
      <ul>
        <li>Кэш чтения <code>.env</code> по mtime/размеру в <code>App/config.py</code>.</li>
        <li>Отключение алгоритма Нейгла (<code>TCP_NODELAY</code>) на обработчике <code>App/web_server.py</code>.</li>
        <li>Многопоточный OCR: 4 полосы для названий и 2 числовые полосы при ≥5 строках, с блокировками и бюджетами.</li>
        <li>Параллельные OCR-повторы изолированных количеств на прогретых полосах названий.</li>
        <li>Фильтр фрагментированных повторов каталога (<code>catalog_retry.py</code>) и порог смешанного шрифта 0.93.</li>
        <li>Отказ от английского повтора для читаемого чистого кириллического текста; защита уверенного выбора от замены менее уверенным.</li>
        <li>Короткий fallback-поиск по каталогу (<code>short_ok=True</code>) и обобщённое определение переноса по дефису.</li>
        <li>Уникальное распределение строк счёта через глобальное <code>maximum_assignment</code> и веса <code>document_categories.rank</code>.</li>
      </ul>
    </div>
    <div>
      <h4>Проверка</h4>
      <ul>
        <li><code>python -m pytest -q</code>: <strong>250 passed, 54 subtests passed</strong> (10.41 с).</li>
        <li><code>py_compile</code> изменённых модулей — успешно.</li>
        <li>Два независимых полных свежих HTTP-прохода по 30 фото WhatsApp — 30/30 complete, 30/30 consistent в каждом.</li>
        <li>Все 30 фото ≤400 мс; максимум 342.10 мс (проход 2) и 355.51 мс (проход 1).</li>
        <li>Подвыборка OCR-проверки подтвердила сохранение качества: чистые переносы, смешанный шрифт, кириллица, каталожные повторы и английский fallback.</li>
      </ul>
    </div>
  </div>
</section>
"""

    footer = """
<div class="footer">
  Отчёт сгенерирован скриптом <code>scripts/report_analog_ranker.py</code> из данных
  <code>reports/analog_20261230/</code> и модели <code>App/invoicing/analog_ranker.json</code>.
  Все графики — inline SVG, внешние ресурсы не используются.
</div>
"""

    html_doc = f"""<!doctype html>
<html lang="ru">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Документные аналоги 1С · ранжировщик и производительность</title>
<style>{css}</style>
</head>
<body>
<main>
  <h1>Документные аналоги 1С: обученный ранжировщик и проверка производительности</h1>
  <p class="subtitle">Монотонно ограниченная модель <code>analog_logreg_v1</code> на 37 признаках,
  объяснимый top-3 с вкладами, безопасное уникальное распределение строк счёта и подтверждённый лимит
  <strong>≤ 400 мс</strong> для каждого из 30 свежих фото WhatsApp на CPU.</p>
  <div class="meta">Снимок данных: 30 декабря 2026 г. · базовый коммит <code>f5f01d5</code> + изменения OCR/pipeline
  в рабочем дереве · каталог 1С: <code>buh_kz_01</code>, снимок остатков 2026-11-11T13:41:04Z · модель обучена
  {esc(model.get('trained_at', '—'))}</div>

  <div class="cards">
    <div class="card"><div class="value">{ranker_cv['auc']:.4f}</div><div class="label">CV AUC (OOF) — выше эвристики {baseline_cv['auc']:.4f}</div></div>
    <div class="card"><div class="value">{ranker_cv['f1']:.4f}</div><div class="label">CV F1 (OOF) — выше эвристики {baseline_cv['f1']:.4f}</div></div>
    <div class="card"><div class="value">37</div><div class="label">признаков в [0, 1]; 2 зафиксированы в 0</div></div>
    <div class="card"><div class="value">{stats2['http_max']:.2f} мс</div><div class="label">максимум полного HTTP (30/30 ≤ 400 мс)</div></div>
    <div class="card"><div class="value">{stats2['http_max']:.1f} / {stats1['http_max']:.1f} мс</div><div class="label">максимумы двух независимых свежих проходов</div></div>
    <div class="card"><div class="value">{len(replaced)} / {len(lost)} / {len(new)}</div><div class="label">заменено / снято / новых строк в replay</div></div>
  </div>

  <section id="summary">
    <h2>Коротко о результате</h2>
    <div class="grid-2">
      <div>
        <h3>Что сделано в модели и подборе</h3>
        <ul>
          <li>37 признаков в [0, 1]: сходство типов/категорий/назначения, токены и символьные n-граммы,
          числа/размеры/атрибуты, бренд/цвет/материал, граф документных связей, прежняя эвристика, штрафы конфликтов.</li>
          <li><code>related_type</code> и <code>price_closeness</code> зафиксированы в 0; штрафные признаки имеют вес ≤ 0;
          остаток и сервисность — жёсткие фильтры, а не признаки сходства.</li>
          <li>Калиброванная вероятность, порог 0.30, top-3 кандидата и объяснимые вклады в logit; дополнительные
          кандидаты вне старого объединения правил/графа требуют вероятность ≥ 0.80.</li>
          <li>Уникальное распределение строк счёта: <code>maximum_assignment</code>, вес <code>document_categories.rank</code>
          106 + 8.9·band + 0.09·position; прямые попадания <code>product_matcher_v1</code> и точные совпадения имеют приоритет.</li>
          <li>Документные аналоги всегда <code>requires_review=True</code>; сохранены запреты на сервисные карточки,
          неоднозначные ID, нехватку остатка/неподходящую единицу и <code>conflicting_use</code>.</li>
        </ul>
      </div>
      <div>
        <h3>Что показала проверка</h3>
        <ul>
          <li>5-fold OOF на 178 человеческих парах: AUC <strong>{ranker_cv['auc']:.4f}</strong> против
          {baseline_cv['auc']:.4f}, F1 <strong>{ranker_cv['f1']:.4f}</strong> против {baseline_cv['f1']:.4f}.</li>
          <li>Replay 270 чеков / 1190 строк: 192 замены, 10 снятий небезопасных аналогов, 1 новое заполнение;
          подробные примеры — в разделе 3.</li>
          <li>30 свежих фото WhatsApp на CPU через реальный HTTP: 30/30 complete и consistent в двух проходах;
          максимум <strong>{stats2['http_max']:.2f} мс</strong> (проход 2) и <strong>{stats1['http_max']:.2f} мс</strong> (проход 1).</li>
          <li>В отчёте отдельно показаны сетка (<code>grid_ms</code>), предварительный результат
          (<code>prelim_ms</code>) и полный HTTP для каждого фото, а также ограничения модели.</li>
        </ul>
      </div>
    </div>
  </section>

  {charts_html}
  {replay_html}
  {perf_html}
  {footer}
</main>
<script>{js}</script>
<script>
filterTable('changed-q', '.changed-table', 'changed-count');
document.getElementById('changed-q').addEventListener('input', function () {{
  filterTable('changed-q', '.changed-table', 'changed-count');
}});
</script>
</body>
</html>
"""
    OUTPUT.write_text(html_doc, encoding="utf-8")
    print(f"Wrote {OUTPUT} ({OUTPUT.stat().st_size} bytes)")
    print(
        f"Replay: off={off_filled} on={on_filled} changed={len(changed)} "
        f"replaced={len(replaced)} lost={len(lost)} new={len(new)}"
    )
    print(
        f"Fresh pass 2: max_http={stats2['http_max']:.2f} ms, "
        f"max_grid={stats2['grid_max']:.2f} ms, max_prelim={stats2['prelim_max']:.2f} ms"
    )


if __name__ == "__main__":
    main()
