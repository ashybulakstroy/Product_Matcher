"""Train the project FastestDet grid locator from verified grids or PicoDet pseudo-labels."""
from __future__ import annotations

import argparse
import csv
import importlib
import io
import hashlib
import json
from datetime import datetime, timezone
from .iq_safe_learning import backup, digest
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn

from App.grid.receipt_roi_validator import ReceiptValidator

ROOT = Path(__file__).resolve().parents[2]

FASTEST_COMMIT = "50473cd155cb088aa4a99e64ff6a4b3c24fa07e1"
FASTEST_URL = "https://github.com/dog-qiuqiu/FastestDet.git"


def fastdet_backbone(cache: Path) -> nn.Module:
    repo = cache / "FastestDet"
    if not (repo / ".git").exists():
        subprocess.run(["git", "clone", "--no-checkout", FASTEST_URL, str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "checkout", FASTEST_COMMIT, "--", "module"], check=True)
    sys.path.insert(0, str(repo))
    from module.detector import Detector

    net = Detector(80, True)
    raw = subprocess.check_output([
        "git", "-C", str(repo), "show",
        f"{FASTEST_COMMIT}:weights/weight_AP05:0.253207_280-epoch.pth",
    ])
    net.load_state_dict(torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True))
    net.detect_head = nn.Identity()
    return net.eval().requires_grad_(False)


def tensor_image(image: np.ndarray) -> torch.Tensor:
    small = cv2.resize(image, (160, 224), interpolation=cv2.INTER_LINEAR)
    return torch.from_numpy(small).permute(2, 0, 1).float() / 255


def collect(images: list[Path], labeler: ReceiptValidator, output: Path) -> list[tuple[torch.Tensor, torch.Tensor]]:
    output.mkdir(parents=True, exist_ok=True)
    labels = output / "pseudolabels.csv"
    data = []
    with labels.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(["image", "width", "height", "x1", "y1", "x2", "y2", "status"])
        for path in images:
            image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                writer.writerow([path, "", "", "", "", "", "", "decode_failed"])
                continue
            h, w = image.shape[:2]
            boxes = labeler.table(image)
            if len(boxes) == 1:
                box = np.asarray(boxes[0]["xyxy"], np.float32) / [w, h, w, h]
                if not np.isfinite(box).all() or box[2] <= box[0] or box[3] <= box[1]:
                    status = "invalid_box"
                    target = None
                else:
                    status = "pseudo_label"
                    target = torch.from_numpy(box)
            elif len(boxes) == 0:
                status, target = "no_table", None
            else:
                status, target = "ambiguous", None
            writer.writerow([path, w, h, *(target.tolist() if target is not None else [""]*4), status])
            if target is not None:
                data.append((tensor_image(image), target))
    return data


class GridLocator(nn.Module):
    def __init__(self, backbone: nn.Module):
        super().__init__()
        self.net = nn.Sequential(
            backbone,
            nn.Sequential(
                nn.Conv2d(96, 12, 1),
                nn.BatchNorm2d(12),
                nn.SiLU(),
                nn.Flatten(),
                nn.Linear(12 * 14 * 10, 256),
            ),
        )
        self.register_buffer("bins", (torch.arange(64) + .5) / 64)

    def forward(self, x):
        z = self.net(x).reshape(-1, 4, 64)
        return (z.softmax(-1) * self.bins).sum(-1)


def train(data, backbone, epochs: int, batch: int, seed: int, weights=None, lr_scale=1.0) -> GridLocator:
    torch.manual_seed(seed)
    x, y = map(torch.stack, zip(*data))
    model = GridLocator(backbone).train()
    if weights is not None:
        model.load_state_dict(weights, strict=True)
    opt = torch.optim.AdamW([
        {"params": model.net[0].parameters(), "lr": .00025 * lr_scale},
        {"params": model.net[1].parameters(), "lr": .001 * lr_scale},
    ])
    bins = model.bins
    for epoch in range(epochs):
        order = torch.randperm(len(x))
        total = 0.0
        for ix in order.split(batch):
            xb, yb = x[ix], y[ix]
            shift = (torch.rand(len(ix), 2) - .5) * .08
            affine = torch.eye(2, 3).repeat(len(ix), 1, 1)
            affine[:, 0, 2] = -2 * shift[:, 0]
            affine[:, 1, 2] = -2 * shift[:, 1]
            grid = nn.functional.affine_grid(affine, xb.shape, align_corners=False)
            xb = nn.functional.grid_sample(xb, grid, padding_mode="border", align_corners=False)
            yb = (yb + shift.repeat(1, 2)).clamp(0, 1)
            logits = model.net(xb).reshape(-1, 4, 64)
            target = (-.5 * ((yb[:, :, None] - bins) / .025) ** 2).softmax(-1)
            loss = -(target * logits.log_softmax(-1)).sum(-1).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * len(ix)
        print(f"epoch {epoch+1}/{epochs} loss={total/len(x):.4f}", flush=True)
    return model.eval()


def export(model: GridLocator, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    sample = torch.rand(1, 3, 224, 160)
    torch.onnx.export(model, sample, str(path), opset_version=17, dynamo=False,
                      input_names=["image"], output_names=["bounds"])
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    actual = session.run(["bounds"], {"image": sample.numpy()})[0]
    np.testing.assert_allclose(actual, model(sample).detach().numpy(), atol=1e-5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verified-dataset", type=Path)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument("images", nargs="?", type=Path, help="Каталог изображений для обучения")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--work-dir", type=Path, default=ROOT / "reports/fastest_training")
    parser.add_argument("--picodet", type=Path, default=ROOT / "models/picodet_layout_1x_table.onnx")
    parser.add_argument("--epochs", type=int, default=120)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--seed", type=int, default=38)
    parser.add_argument("--min-images", type=int, default=8)
    parser.add_argument("--weights", type=Path, help="Trusted V8 checkpoint; warm start, fresh optimizer")
    parser.add_argument("--allow-fresh", action="store_true")
    parser.add_argument("--lr-scale", type=float, default=None)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(args.threads)
    if bool(args.images) == bool(args.verified_dataset):
        parser.error("Specify either images or --verified-dataset")
    if args.epochs < 1 or args.batch_size < 1:
        parser.error("Invalid training settings")
    active = ROOT / "models/fastest_grid.onnx"
    if args.output and (args.output.resolve() == active.resolve() or args.output.exists()):
        parser.error("Output must be a new file, never active model")
    if args.verified_dataset:
        from .gridlocator_filter_v11 import verified
        args.output = args.output or args.work_dir / "candidate.onnx"
        if args.output.resolve() == active.resolve():
            parser.error("Cannot replace active model")
        if not args.verified_dataset.is_dir():
            parser.error("Missing dataset")
        verified_items = list(verified(args.verified_dataset))
        data = [(tensor_image(im), torch.from_numpy(box)) for im, box in verified_items]
        print(f"Verified samples: {len(data)}")
        if args.check_only:
            return
    else:
        if args.check_only:
            parser.error("--check-only requires --verified-dataset")
        args.output = args.output or args.work_dir / "candidate.onnx"
        images = sorted(p for p in args.images.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"})
        if not images:
            parser.error(f"В каталоге нет изображений: {args.images}")
        if args.epochs < 1 or args.batch_size < 1:
            parser.error("--epochs и --batch-size должны быть больше нуля")
        args.work_dir.mkdir(parents=True, exist_ok=True)
        labeler = ReceiptValidator(args.picodet, threads=args.threads, allow_spinning=False)
        try:
            data = collect(images, labeler, args.work_dir)
        finally:
            del labeler
        print(f"Фото: {len(images)}, однозначные рамки PicoDet: {len(data)}", flush=True)
    if len(data) < args.min_images:
        parser.error(f"Недостаточно размеченных фото: {len(data)} из требуемых {args.min_images}")
    if bool(args.weights) == bool(args.allow_fresh):
        parser.error("Specify --weights or explicitly --allow-fresh")
    if args.weights and not args.verified_dataset:
        parser.error("Warm start requires verified dataset")
    if args.lr_scale is None: args.lr_scale = .1 if args.weights else 1.0
    if not 0 < args.lr_scale <= 1: parser.error("Invalid lr scale")
    if args.output.resolve() == active.resolve() or args.output.exists():
        parser.error("Output must be a new file, never active model")
    if args.output.suffix.lower() != '.onnx': parser.error("Expected .onnx")
    run = args.work_dir / ('run_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    run.mkdir(parents=True, exist_ok=False)
    active_hash = digest(active)
    backup(active, ROOT / 'models/grid_backups')
    weights = None
    if args.weights:
        ck = torch.load(args.weights, map_location='cpu', weights_only=True)
        if ck.get('architecture') != 'GridLocator-v1': raise ValueError('Incompatible checkpoint')
        weights = ck['state_dict']
    samples = ([{'pixels_sha256': hashlib.sha256(im).hexdigest(), 'box': box.tolist()} for im, box in verified_items]
               if args.verified_dataset else [{'tensor_sha256': hashlib.sha256(x.numpy().tobytes()).hexdigest(), 'box': y.tolist()} for x,y in data])
    manifest = dict(samples=samples, dataset=str(args.verified_dataset or args.images), active_sha256=active_hash,
                    parent_checkpoint_sha256=digest(args.weights) if args.weights else None, epochs=args.epochs,
                    batch_size=args.batch_size, seed=args.seed, lr_scale=args.lr_scale, status='started')
    (run/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    backbone = fastdet_backbone(args.work_dir / "cache")
    model = train(data, backbone, args.epochs, args.batch_size, args.seed, weights, args.lr_scale)
    torch.save({'architecture':'GridLocator-v1','state_dict':model.state_dict()},run/'checkpoint.pt')
    export(model, run/'candidate.onnx')
    if digest(active)!=active_hash: raise RuntimeError('Active model changed externally')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('xb') as f: f.write((run/'candidate.onnx').read_bytes())
    manifest.update(status='complete',candidate_sha256=digest(args.output),checkpoint_sha256=digest(run/'checkpoint.pt'))
    (run/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(f"ONNX сохранён: {args.output}; checkpoint: {run/'checkpoint.pt'}")


if __name__ == "__main__":
    main()
