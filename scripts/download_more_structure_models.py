"""Download pinned, publicly published ONNX table-structure candidates."""
import hashlib,os
from pathlib import Path
import requests
ROOT=Path(__file__).resolve().parent.parent
MODELS=[('Xenova/table-transformer-structure-recognition','onnx/model_quantized.onnx','tatr_original_int8.onnx'),('Xenova/table-transformer-structure-recognition-v1.1-pub','onnx/model_quantized.onnx','tatr_v11_pub_int8.onnx'),('Xenova/table-transformer-structure-recognition-v1.1-fin','onnx/model_quantized.onnx','tatr_v11_fin_int8.onnx'),('PaddlePaddle/RT-DETR-L_wireless_table_cell_det_onnx','inference.onnx','rtdetr_wireless.onnx')]
def main():
 for repo,remote,local in MODELS:
  try:
   info=requests.get('https://huggingface.co/api/models/'+repo,timeout=30);info.raise_for_status();sha=info.json()['sha'];target=ROOT/'models'/local
   if not target.exists():
    tmp=Path(os.environ['TEMP'])/('prj19_'+local)
    with requests.get(f'https://huggingface.co/{repo}/resolve/{sha}/{remote}',stream=True,timeout=(30,180)) as response:
     response.raise_for_status()
     with tmp.open('wb') as f:
      for part in response.iter_content(1024*1024):
       if part:f.write(part)
    target.write_bytes(tmp.read_bytes());tmp.unlink()
   print(repo,sha,target.stat().st_size,hashlib.sha256(target.read_bytes()).hexdigest(),flush=True)
  except Exception as e:print('ERROR',repo,type(e).__name__,str(e),flush=True)
if __name__=='__main__':main()
