from benchmark_integrated import (
    T,
    ROOT,
    Path,
    json,
    grid_runner,
    read_image,
    model,
    LongReceiptFallback,
    FairScanPaper,
    np,
)


def check():
    records = [
        json.loads(l) for l in (T / "grid38_installed85.jsonl").read_text().splitlines()
    ]
    seg = model()
    assert seg.session.session.get_session_options().intra_op_num_threads == 4
    paper = LongReceiptFallback(FairScanPaper())
    rows = []
    with grid_runner() as (solve, det):
        for i, item in enumerate(records, 1):
            im = read_image(Path(item["file"]))
            a = item["cpu"]
            seg.early_exit = False
            r = solve(im, det, seg, missing_table_fallback=paper)
            assert not det.fastest_error
            same = (
                r["state"],
                r.get("row_count"),
                r.get("columns"),
                r["total_row"]["state"],
            ) == (a["state"], a["rows"], a["cols"], a["total"]["state"])
            gap = (
                float(np.linalg.norm(np.array(a["cells"]) - r["cells"], axis=-1).max())
                if same and a["cells"]
                else None
            )
            row = dict(
                id=i,
                fast=r["routing"]["decision"] == "fastest_grid",
                same=same,
                gap=gap,
                ref=a["rows"],
                actual=r.get("row_count"),
            )
            if i in (21, 25, 64, 80, 81) or r["timings_ms"].get("retry"):
                seg.early_exit = True
                alt = solve(im, det, seg, missing_table_fallback=paper)
                row.update(
                    skipped=bool(alt.get("retry_skipped")),
                    early_same=r["cells"] == alt["cells"]
                    and r["state"] == alt["state"]
                    and r["total_row"]["state"] == alt["total_row"]["state"],
                )
            rows.append(row)
    with grid_runner(cpu=True, weights=T / "missing_test38.onnx") as (solve, det):
        assert det.fastest_error and det.fastest is None
        r = solve(im, det, seg, missing_table_fallback=paper)
        assert r["routing"]["fastest_error"]
    (ROOT / "reports/installed_fastest.json").write_text(json.dumps(rows, indent=2))
    print(
        sum(r["fast"] for r in rows),
        [r for r in rows if not r["same"] or (r["gap"] or 0) > 4 or "skipped" in r],
    )


if __name__ == "__main__":
    check()
