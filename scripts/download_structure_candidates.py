"""Download an ONNX structure-recognition candidate, preserving source revision."""
import hashlib,os
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parent.parent
api='https://huggingface.co/api/models/Xenova/table-transformer-structure-recognition-v1.1-all'
info=requests.get(api,timeout=30);info.raise_for_status();sha=info.json()['sha']
name='model_quantized.onnx';target=ROOT/'models/table_transformer_v11_all_quantized.onnx'
if not target.exists():
 tmp=Path(os.environ['TEMP'])/'table_transformer_v11_download.onnx'
 with requests.get('https://huggingface.co/Xenova/table-transformer-structure-recognition-v1.1-all/resolve/'+sha+'/onnx/'+name,stream=True,timeout=(30,180)) as r:
  r.raise_for_status()
  with tmp.open('wb') as f:
   for c in r.iter_content(1024*1024):
    if c:f.write(c)
 target.write_bytes(tmp.read_bytes());tmp.unlink()
print('revision',sha,'bytes',target.stat().st_size,'sha256',hashlib.sha256(target.read_bytes()).hexdigest())
for name,expected in [('en_ppstructure_mobile_v2_SLANet.onnx','2cae17d16a16f9df7229e21665fe3fbe06f3ca85b2024772ee3e3142e955aa60'),('ch_ppstructure_mobile_v2_SLANet.onnx','ddfc6c97ee4db2a5e9de4de8b6a14508a39d42d228503219fdfebfac364885e3')]:
 target=ROOT/'models'/name
 if not target.exists():
  tmp=Path(os.environ['TEMP'])/name
  url='https://www.modelscope.cn/models/RapidAI/RapidTable/resolve/v2.0.0/'+name
  with requests.get(url,stream=True,timeout=(30,180)) as r:
   r.raise_for_status()
   with tmp.open('wb') as f:
    for c in r.iter_content(1024*1024):
     if c:f.write(c)
  if hashlib.sha256(tmp.read_bytes()).hexdigest()!=expected:raise ValueError('SHA256 mismatch: '+name)
  target.write_bytes(tmp.read_bytes());tmp.unlink()
 if hashlib.sha256(target.read_bytes()).hexdigest()!=expected:raise ValueError('SHA256 mismatch: '+name)
 print(name,target.stat().st_size,expected)
