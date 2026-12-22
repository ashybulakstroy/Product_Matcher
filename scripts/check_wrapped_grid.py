"""Regression check for a receipt with one multiline item and a saved reference mesh."""
import argparse
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "App" / "grid"))
from fastest_grid import FastestGrid, _wrapped_product


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    args = parser.parse_args()
    image = cv2.imdecode(np.fromfile(args.job / "original.png", np.uint8), cv2.IMREAD_COLOR)
    with np.load(args.job / "grid_mesh.npz") as mesh:
        reference = mesh["cells"]
    result, route = FastestGrid().solve(image)
    assert route == "wrapped_product", route
    assert result["total_row"]["state"] == "boxed_candidate"
    cells = np.asarray(result["cells"]).reshape(result["row_count"], result["columns"], 32, 2)
    assert cells.shape == reference.shape
    # Extra fold vertices can move along an edge. Compare distances to the
    # entire contour in both directions, independently for each cell.
    errors = []
    for a, b in zip(cells.reshape(-1,32,2), reference.reshape(-1,32,2)):
        for source, target in ((a,b), (b,a)):
            contour = np.float32(target)
            errors.extend(abs(cv2.pointPolygonTest(contour, (float(x),float(y)), True))
                          for x,y in source)
    assert max(errors) < 3, max(errors)
    for upper, lower in zip(cells, cells[1:]):
        combined = upper.copy()
        combined[:,16:25] = lower[:,16:25]
        assert not _wrapped_product(image, combined)
    print(f"{len(cells)} rows, max contour difference {max(errors):.2f} px, "
          f"{len(cells)-1} merged pairs rejected")


if __name__ == "__main__":
    main()
