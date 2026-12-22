"""Evaluate official Flattener bundle on CPU; outputs remain in TEMP."""
import json
import os
import time
import traceback
from pathlib import Path
from flattener.scan.pipeline import Scanner
from flattener.scan.io import save_scan_files

ROOT=Path(__file__).resolve().parent.parent
out=Path(os.environ['TEMP'])/'grid_maker_flattener'
out.mkdir(exist_ok=True)
inventory=json.loads((ROOT/'data/dataset_inventory.json').read_text(encoding='utf8'))
start=time.perf_counter()
scanner=Scanner.load(str(ROOT/'models/flattener/manifest.json'),device='cpu',backend='onnx')
result={'model':'flattener-scan 1.1.1 / bundle 1.1.0','load_ms':(time.perf_counter()-start)*1000,'images':[]}
for name in ['receipt_short_51040.jpg','receipt_fold_36981.jpg','receipt_long_grid.png','receipt_29464.jpg','receipt_32596.jpg','receipt_2142830502.jpg']:
    item=next(x for x in inventory['images'] if any(s.replace('\\','/').endswith('/'+name) for s in x['sources']))
    entry={'case':name,'sha256':item['sha256']}
    t=time.perf_counter()
    try:
        scan=scanner.scan(str(ROOT/item['path']))
        entry['scan_ms']=(time.perf_counter()-t)*1000
        path=out/(item['sha256'][:12]+'.jpg')
        save_scan_files(scan,str(path),overwrite=True)
        entry.update(status='returned',output=str(path))
    except Exception:
        entry.update(status='error',error=traceback.format_exc(),scan_ms=(time.perf_counter()-t)*1000)
    result['images'].append(entry)
    (out/'results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf8')
    print(name,entry['status'],round(entry['scan_ms']),flush=True)
