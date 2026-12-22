"""Copy identifiable source images from project 18, preserving provenance.

Do not infer document identity or ground truth from filenames or detector output.
"""
import hashlib
import json
import shutil
from pathlib import Path

SOURCE = Path(r'C:\Work\Projects\Prj_18_OCR_2')
ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / 'data' / 'input'
DEST.mkdir(parents=True, exist_ok=True)
paths = sorted((SOURCE / 'data' / 'output').glob('*/input.bin'))
paths += sorted((SOURCE / 'App' / 'tests').glob('receipt*.*'))
paths += sorted((SOURCE / 'App' / 'tests' / 'fixtures').glob('receipt*.*'))
images = {}
rejected = []
for path in paths:
    data = path.read_bytes()
    if data.startswith(b'\xff\xd8\xff'):
        ext = '.jpg'
    elif data.startswith(b'\x89PNG\r\n\x1a\n'):
        ext = '.png'
    else:
        rejected.append(str(path.relative_to(SOURCE)))
        continue
    digest = hashlib.sha256(data).hexdigest()
    origin = str(path.relative_to(SOURCE))
    if digest in images:
        images[digest]['sources'].append(origin)
        continue
    name = digest + ext
    (DEST / name).write_bytes(data)
    images[digest] = {'id': digest, 'sha256': digest, 'path': 'data/input/' + name,
                      'sources': [origin], 'document_id': None, 'split': None,
                      'categories': [], 'annotation_status': 'unannotated'}
result = {'source_project': 'Prj_18_OCR_2', 'method': 'bytewise SHA-256',
          'images': list(images.values()), 'rejected_non_images': rejected,
          'note': 'Document identity, categories and splits are not yet verified.'}
(ROOT / 'data' / 'dataset_inventory.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
print(f'Unique images: {len(images)}; duplicate sources: {len(paths)-len(images)-len(rejected)}; rejected: {len(rejected)}')
