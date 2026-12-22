"""Run against the local WhatsApp regression fixtures, never writing to real jobs."""
import os
import sys
import tempfile
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from fastapi.testclient import TestClient
from App.web_server import app


def upload(client, prefix, fresh=False):
    photo=next((ROOT/'data/output').glob(prefix+'*/input.bin')).read_bytes()
    t=time.perf_counter()
    key=client.post('/api/jobs',files={'file':('photo.jpg',photo)},data={'fresh':fresh}).json()['id']
    while (job:=client.get(f'/api/jobs/{key}?wait=true&images_by_url=true').json())['status']=='running':
        pass
    assert job['status']=='done',job['error']
    result=job['result']
    assert result['math_match']
    print(prefix,round(1000*(time.perf_counter()-t)),result.get('cache','OCR'))
    return result


def wait(client, result):
    for _ in range(200):
        trace=client.get('/api/jobs/'+result['job_id']+'/training').json()
        if trace['status']=='done':
            return trace
        time.sleep(.05)
    raise TimeoutError(result['job_id'])


def main():
    with tempfile.TemporaryDirectory(dir=os.environ['TEMP']) as tmp:
        os.environ['OUTPUT_DIR']=tmp
        with TestClient(app) as client:
            a=upload(client,'2408c5')
            assert 'Ø125' in a['rows'][0]['cells']['name']['text']
            wait(client,a)
            b=upload(client,'2408c5')
            assert b['cache']['hit'] and a['job_id']!=b['job_id']
            assert wait(client,b)['reason']=='duplicate'
            name=b['rows'][0]['cells']['name']
            name['text']+=' проверка'
            b['rows'][1]['cells']['price']['text']='900'
            response=client.put('/api/jobs/'+b['job_id']+'/receipt',json=b)
            response.raise_for_status()
            wait(client,b)
            replay=upload(client,'2408c5')
            assert replay['cache']['manual'] and replay['rows'][1]['cells']['price']['text']=='900'
            fresh=upload(client,'2408c5',True)
            assert 'cache' not in fresh and fresh['rows'][0]['cells']['name']['text']==name['text']
            result=upload(client,'d7a46b')
            wait(client,result)
            second=upload(client,'d7a46b',True)
            assert 'template_repair' in second['geometry']['timings_ms']
            assert 'Ø230' in second['rows'][0]['cells']['name']['text']
            for prefix, expected in [('16555f',['Ø3,2','Ø3 (']),('39a90b',['Ø25']),('7271da',['Ø2.5']),
                                     ('44a164',['06325-8','1000']),('26a772',['№01','300,25'])]:
                result=upload(client,prefix)
                text=' '.join(r['cells']['name']['text'] for r in result['rows'])
                assert all(part in text for part in expected),text
        with TestClient(app) as client:
            assert upload(client,'2408c5')['cache']['manual']
    print('OK')


if __name__=='__main__':
    main()
