"""Evaluate Grid Maker polygons with OCR2's own recognizer and arithmetic."""
import argparse
import json
import sys
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]


def photos(folder, whatsapp):
    sys.path.insert(0, str(ROOT/'scripts'))
    from batch_receipt_grid import grid_runner, read_image, model, LongReceiptFallback, FairScanPaper
    seg = model()
    paper = LongReceiptFallback(FairScanPaper())
    with grid_runner() as (solve, det):
        for path in sorted(folder.iterdir()):
            if whatsapp and not path.name.startswith("WhatsApp"):
                continue
            if path.suffix.lower() not in ('.jpg','.jpeg','.png','.bin','.bmp','.webp'):
                continue
            im = read_image(path)
            if im is None:
                yield dict(files=[str(path)],state='unreadable')
                continue
            result = solve(im, det, seg, missing_table_fallback=paper)
            yield dict(files=[str(path)], **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--archive', type=Path, help='Saved grid benchmark JSON')
    source.add_argument('--input', type=Path, default=ROOT/'data/input')
    parser.add_argument('--ocr2', type=Path, default=ROOT.parent/'Prj_36_OCR2')
    parser.add_argument('--out', type=Path)
    parser.add_argument('--whatsapp', action='store_true')
    args = parser.parse_args()
    out = (args.out or Path(tempfile.mkdtemp(prefix='grid38_quality_'))).resolve()
    out.mkdir(parents=True,exist_ok=True)
    print(out, flush=True)
    if args.archive:
        data = json.loads(args.archive.read_text(encoding='utf-8-sig'))
    else:
        data = list(photos(args.input.resolve(), args.whatsapp))
    if args.whatsapp:
        data = [r for r in data if Path(r['files'][0]).name.startswith('WhatsApp')]
    if not data:
        parser.error('No receipt photos')
    keys = ('id','files','state','reasons','header_rows','cells','row_count','columns','total_row')
    (out/'grids.json').write_text(json.dumps([{k:r.get(k) for k in keys} for r in data],default=str),encoding='utf8')
    ocr = args.ocr2.resolve()
    subprocess.run([ocr/'.venv/Scripts/python.exe',Path(__file__).with_name('ocr_quality_worker.py').resolve(),
                    ocr,out],cwd=ocr,check=True)
    if __package__:
        from .report_ocr_quality import render
    else:
        from report_ocr_quality import render
    render(out)


if __name__=='__main__':
    main()
