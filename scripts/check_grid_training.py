"""CPU integration check against an existing, unedited successful web job."""
from pathlib import Path
import argparse
import json
import os
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('photo', type=Path)
    photo = parser.parse_args().photo.read_bytes()
    with tempfile.TemporaryDirectory(dir=os.environ['TEMP']) as tmp:
        root = Path(tmp)
        os.environ['OUTPUT_DIR'] = str(root/'output')
        from fastapi.testclient import TestClient
        from App.web_server import app
        from App.train.collector import verified, VERDICT, rejection, ACCEPT
        folder = root/'output'

        def verdict(key, previous=None):
            path = folder/key/VERDICT
            for _ in range(200):
                if path.exists():
                    value = json.loads(path.read_bytes())
                    if value != previous:
                        return value
                time.sleep(.05)
            raise TimeoutError(key)

        with TestClient(app) as client:
            files = {'file':('test.jpg', photo)}
            first = client.post('/api/process', files=files).json()['job_id']
            label = verdict(first)
            assert label['tier'] in ACCEPT, label
            other = client.post('/api/jobs', files=files, data={'fresh':'false'}).json()['id']
            assert verdict(other)['reason'] == 'duplicate'
            trace = client.get(f'/api/jobs/{other}/training').json()
            assert trace['status'] == 'done' and trace['reason'] == 'duplicate', trace
            assert all(s['thread_cpu_ms'] >= 0 and s['wall_ms'] >= 0 for s in trace['samples'])
            assert trace['samples'][0]['name'] == 'Повторное фото из кеша'
            assert len(list(verified(folder, root/'holdout'))) == 1
            (root/'holdout').mkdir()
            (root/'holdout'/'control.jpg').write_bytes(photo)
            assert not list(verified(folder, root/'holdout'))
            receipt = json.loads((folder/first/'receipt.json').read_bytes())
            assert rejection(dict(receipt, math_match=False)) == 'math_failed'
            assert rejection(dict(receipt, ocr_validation_status='review',
                                  numeric_auto_corrections={'status':'applied'})) is None
            edited = folder/first/'receipt_edited.json'
            edited.write_text(json.dumps(receipt),encoding='utf8')
            app.state.collector.submit(first)
            updated = verdict(first,label)
            assert updated['tier'] in ACCEPT
            assert len(list(verified(folder,root/'empty'))) == 1
            edited.write_text(json.dumps(dict(receipt,math_match=False)),encoding='utf8')
            assert not list(verified(folder, root/'empty'))
            app.state.collector.submit(first)
            assert verdict(first,updated)['reason'] == 'math_failed'
        with TestClient(app) as client:
            assert verdict(first)['tier'] == 'REJECTED'
            assert not list(verified(folder, root/'empty'))
        print('OK: API, duplicate, holdout, arithmetic, edit, restart')


if __name__ == '__main__':
    main()
