"""Run the actual grid_runner in matched pairs, with held-out validation weights."""

from batch_receipt_grid import (
    grid_runner,
    model,
    LongReceiptFallback,
    FairScanPaper,
    read_image,
    ROOT,
    cv2,
    np,
    time,
    json,
    Path,
    os,
)
import sys
from contextlib import ExitStack

T = Path(os.environ["TEMP"])
cv2.setNumThreads(4)


def bench(full, cpu=False):
    old = [
        json.loads(l) for l in (T / "grid38_installed85.jsonl").read_text().splitlines()
    ]
    wa = json.loads((T / "grid38_stock.json").read_text())["files"]
    seg = model()
    paper = LongReceiptFallback(FairScanPaper())
    rows = []
    for g in [0, 1, 2] if full else [-1]:
        with ExitStack() as stack:
            runners = {
                k: stack.enter_context(
                    grid_runner(
                        cpu=cpu,
                        fastest=k != "base",
                        weights=T / f"grid_fold_{g}.onnx" if full else None,
                    )
                )
                for k in ["base", "new"]
            }
            blank = np.zeros((640, 480, 3), np.uint8)
            for _, det in runners.values():
                det.table(blank)
                if det.fastest:
                    det.fastest.solve(blank)
            for j in range(1 if full else 2):
                for i in range(g, len(old), 3) if full else range(4):
                    f = Path(old[i]["file"]) if full else ROOT / "data/input" / wa[i]
                    pair = {}
                    for key in ["base", "new"] if (i + j) % 2 else ["new", "base"]:
                        solver, det = runners[key]
                        t = time.perf_counter()
                        im = read_image(f)
                        r = solver(im, det, seg, begin=t, missing_table_fallback=paper)
                        ms = (time.perf_counter() - t) * 1000
                        assert not det.fastest_error, det.fastest_error
                        pair[key] = r
                        rows.append(
                            dict(
                                id=i + 1,
                                run=j,
                                key=key,
                                ms=ms,
                                backend=det.backend,
                                decision=r["routing"]["decision"],
                                why=r["routing"].get("fastest_decision"),
                                route=r["route"],
                                state=r["state"],
                                count=r.get("row_count"),
                            )
                        )
                    a, b = pair["base"], pair["new"]
                    same = (
                        all(
                            a.get(k) == b.get(k)
                            for k in ["row_count", "columns", "state"]
                        )
                        and a["total_row"]["state"] == b["total_row"]["state"]
                    )
                    gap = (
                        float(
                            np.linalg.norm(
                                np.array(a["cells"]) - b["cells"], axis=-1
                            ).max()
                        )
                        if same and a["cells"]
                        else None
                    )
                    for item in rows[-2:]:
                        item.update(same=same, gap=gap)
        print(g, flush=True)
    for k in ["base", "new"]:
        a = [r for r in rows if r["key"] == k]
        v = np.array([r["ms"] for r in a]).reshape(1 if full else 2, -1).mean(0)
        print(
            k,
            set(r["backend"] for r in a),
            np.percentile(v, [0, 50, 95, 100]).round(1),
            sum(r["decision"] == "fastest_grid" for r in a),
            [r["id"] for r in a if not r["same"]],
            max(r["gap"] or 0 for r in a),
            flush=True,
        )
    (
        ROOT / "reports" / ("integrated_full.json" if full else "integrated_wa.json")
    ).write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    bench("full" in sys.argv, "cpu" in sys.argv)
