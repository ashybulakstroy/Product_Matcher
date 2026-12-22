"""Detect long receipt paper and fit one grid on overlapping UNet masks."""
import argparse
import json
import math
import os
import sys
from pathlib import Path
import time
from contextlib import contextmanager

import cv2
import numpy as np

if __name__ == "__main__" and "--single-runtime" in sys.argv[1:]:
    # Choose the wheel before any model imports onnxruntime.
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'.venv/grid-directml'))

from compare_saved_successful_grids import read_image
from printed_rule_grid import line_mask
from receipt_grid_pipeline import blank_result, elapsed, fit_grid_roi, model, solve
from receipt_roi_validator import ReceiptValidator

ROOT = Path(__file__).resolve().parents[2]
LONG_RATIO = 3.0


class FairScanPaper:
    def __init__(self, threads=4):
        os.environ.setdefault("KMP_BLOCKTIME","0")
        os.environ.setdefault("OMP_WAIT_POLICY","PASSIVE")
        import segmentation_models_pytorch as smp
        import torch

        self.torch = torch
        torch.set_num_threads(threads)
        self.net = smp.DeepLabV3Plus(
            encoder_name="mobilenet_v2", encoder_weights=None, in_channels=3, classes=1
        )
        weights = torch.load(ROOT / "models/receipt_detectors/fairscan.pt",
                             map_location="cpu", weights_only=True)
        self.net.load_state_dict(weights)
        self.net.eval()
        self.mean = np.array([.485,.456,.406], np.float32)
        self.std = np.array([.229,.224,.225], np.float32)

    def locate(self, image):
        height, width = image.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(image, (256,256), interpolation=cv2.INTER_LINEAR),
                           cv2.COLOR_BGR2RGB)
        pixels = (rgb.astype(np.float32)/255-self.mean)/self.std
        tensor = self.torch.from_numpy(np.ascontiguousarray(pixels.transpose(2,0,1)[None]))
        with self.torch.inference_mode():
            mask = (self.net(tensor)[0,0].numpy() >= 0).astype(np.uint8)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None
        contour = max(contours, key=cv2.contourArea)
        # Undo the square network input before measuring the paper.
        points = contour.astype(np.float32)*[width/256, height/256]
        points = points.astype(np.float32)
        center, (a,b), angle = cv2.minAreaRect(points)
        if min(a,b)<1:
            return None
        occupancy = float(cv2.contourArea(points)/(a*b))
        frame_area = float(cv2.contourArea(points)/(width*height))
        direction = (angle + (90 if b>a else 0)) % 180
        tilt = min(direction%90, 90-direction%90)
        start = points.min(axis=0).ravel()
        end = points.max(axis=0).ravel()
        return {
            "box":[*start.tolist(),*end.tolist()],
            "outline":cv2.boxPoints((center,(a,b),angle)).tolist(),
            "ratio":float(max(a,b)/min(a,b)),
            "fill":occupancy,
            "frame_area":frame_area,
            "vertical":bool(45 < direction < 135),
            "tilt":float(tilt),
            "usable":bool(.04 <= frame_area <= .92 and occupancy >= .73),
        }


def paper_roi(shape, paper):
    height,width = shape[:2]
    x0,y0,x1,y1 = paper["box"]
    paper_width, paper_height = x1-x0,y1-y0
    px = max(10, paper_width*(.04 if paper["vertical"] else .09))
    py = max(10, paper_height*(.09 if paper["vertical"] else .04))
    return [max(0,math.floor(x0-px)),max(0,math.floor(y0-py)),
            min(width,math.ceil(x1+px)),min(height,math.ceil(y1+py))]


def long_grid(image, paper, segmenter, *, resolution=448, tile_aspect=2.04,
              refine_folds=False, compare_folds=False):
    height,width = image.shape[:2]
    roi = paper_roi(image.shape,paper)
    result = fit_grid_roi(image,segmenter,roi,[],resolution=resolution,tile_aspect=tile_aspect,
                          align_ink=True,refine_folds=refine_folds,compare_folds=compare_folds)
    _mark_edges(result,width,height)
    if "fold_baseline" in result:
        _mark_edges(result["fold_baseline"],width,height)
    return result


def _mark_edges(result, width, height):
    if result["cells"]:
        all_points = np.asarray(result["cells"]).reshape(-1,2)
        first = all_points.min(axis=0)
        last = all_points.max(axis=0)
        edges = [side for side,gap in zip(("left","top","right","bottom"),
                 (first[0],first[1],width-1-last[0],height-1-last[1])) if gap <= 3]
        result["frame_edges"] = edges
        if edges:
            result["reasons"].append("at_image_edge")
            if result["state"]=="candidate_supported":
                result["state"]="visible_part_only"


class LongReceiptFallback:
    """Second path after the detector could not locate a single table."""

    def __init__(self, paper_model, *, resolution=448, tile_aspect=2.04):
        self.paper_model = paper_model
        self.resolution = resolution
        self.tile_aspect = tile_aspect

    def locate_timed(self, image):
        start = time.perf_counter()
        paper = self.paper_model.locate(image)
        return paper, elapsed(start)

    def with_paper(self, original, measurement):
        def cached(image, segmenter, **kwargs):
            return self(image, segmenter, measurement=measurement if image is original else None, **kwargs)
        return cached

    def __call__(self, image, segmenter, *, refine_folds=False, compare_folds=False,
                 measurement=None):
        paper, paper_ms = measurement if measurement is not None else self.locate_timed(image)
        kind = "unknown" if paper is None or not paper["usable"] else (
            "long" if paper["ratio"]>=LONG_RATIO else "regular"
        )
        if kind=="long" and paper["tilt"]<=20:
            if not (refine_folds or compare_folds) and self.resolution == 448 and self.tile_aspect == 2.04:
                from receipt_grid_pipeline import _early_candidate
                roi = paper_roi(image.shape, paper)
                l,t,r,b = roi
                if l > 0 and t > 0 and r < image.shape[1] and b < image.shape[0] and 2.65 < (b-t)/(r-l) <= 2.04*1.70:
                    candidate = _early_candidate(image, segmenter, roi, 640, enhance=True)
                    if candidate:
                        candidate.update(route="fairscan_tiled", paper=paper, receipt_length=kind,
                                         early_method="clahe")
                        candidate["timings_ms"]["fairscan"] = paper_ms
                        return candidate
            result = long_grid(image,paper,segmenter,resolution=self.resolution,
                               tile_aspect=self.tile_aspect,refine_folds=refine_folds,
                               compare_folds=compare_folds)
            result["route"] = "fairscan_tiled"
        else:
            result = blank_result()
            result["route"] = "fairscan_no_grid"
            reason = "paper_geometry_unreliable" if kind=="unknown" else (
                "paper_angle_unsupported" if kind=="long" else "missing_table_on_regular_paper"
            )
            result["reasons"].append(reason)
        result.update(paper=paper, receipt_length=kind)
        result["timings_ms"]["fairscan"] = paper_ms
        return result


def _positive_threads(value):
    count = int(value)
    if count < 1:
        raise argparse.ArgumentTypeError("Expected at least one U-Net thread")
    return count


def add_grid_options(parser):
    parser.add_argument("--unet-threads", type=_positive_threads, default=4,
                        help="CPU threads for U-Net (default 4, latency benchmark 12)")
    parser.add_argument("--fastest", action=argparse.BooleanOptionalAction, default=True,
                        help="Try FastestDet before PicoDet when fast-grid is enabled")
    parser.add_argument("--early-exit", action="store_true",
                        help="Experimental: skip retries on weak vertical support. May miss recoverable grids.")
    parser.add_argument("--fast-grid", action=argparse.BooleanOptionalAction, default=True,
                        help="Screen for printed geometry first (default). --no-fast-grid uses original CPU solver.")
    parser.add_argument("--cpu", action="store_true", help="Disable DirectML for PicoDet")
    parser.add_argument("--single-runtime", action="store_true",
                        help="Load the DirectML wheel for both CPU and GPU in this process")


@contextmanager
def grid_runner(*, fast_grid=True, cpu=False, fastest=True, weights=None):
    """Keep models and the optional DirectML worker alive across receipt images."""
    from fast_receipt_grid import AutoDetector, solve_routed
    detector = AutoDetector(cpu=cpu, fastest=fastest, weights=weights) if fast_grid else ReceiptValidator(allow_spinning=False)
    try:
        yield (solve_routed if fast_grid else solve), detector
    finally:
        if fast_grid:
            detector.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("photo",type=Path)
    parser.add_argument("--refine-folds",action="store_true")
    add_grid_options(parser)
    args = parser.parse_args()
    cv2.setNumThreads(4)
    with grid_runner(fast_grid=args.fast_grid, cpu=args.cpu, fastest=args.fastest) as (solver, detector):
        run_photo(parser, args, solver, detector)


def run_photo(parser, args, solver, detector):
    paper_model = FairScanPaper()
    segmenter = model(threads=args.unet_threads)
    segmenter.early_exit = args.early_exit and args.fast_grid
    blank = np.full((256,192,3),255,np.uint8)
    paper_model.locate(blank)
    detector.table(blank)
    line_mask(segmenter,blank,448)
    begin = time.perf_counter()
    image = read_image(args.photo)
    if image is None:
        parser.exit(2, f"Не удалось прочитать {args.photo}\n")
    read_ms = elapsed(begin)
    result = solver(image,detector,segmenter,begin=begin,
                   missing_table_fallback=LongReceiptFallback(paper_model),
                   refine_folds=args.refine_folds)
    result["timings_ms"]["read_decode"] = read_ms
    print(json.dumps(result,ensure_ascii=False))


if __name__ == "__main__":
    main()
