"""Read-only selection of successful saved results from project 18 (no OCR execution)."""
import hashlib,json
from collections import defaultdict
from pathlib import Path

ROOT=Path(__file__).resolve().parent.parent
P18=Path(r'C:\Work\Projects\Prj_18_OCR_2\data\output')
OUT=ROOT/'reports/успешные_результаты_18_индекс.json'

def main():
 inventory=json.loads((ROOT/'data/dataset_inventory.json').read_text(encoding='utf8'))['images']
 lookup={v['sha256']:i for i,v in enumerate(inventory)};all_matches=defaultdict(list)
 for folder in P18.iterdir():
  image=folder/'input.bin';result=folder/'receipt.json';map_file=folder/'rectification_map.npz'
  if not folder.is_dir() or not image.is_file() or not result.is_file() or not map_file.is_file() or not (folder/'original.png').is_file():continue
  sha=hashlib.sha256(image.read_bytes()).hexdigest()
  if sha not in lookup:continue
  try:data=json.loads(result.read_text(encoding='utf8'))
  except (ValueError,OSError):continue
  if not (data.get('status')=='ok' and data.get('math_match') is True and data.get('ocr_validation_status')=='consistent' and data.get('ocr_user_action_required') is False):continue
  all_matches[lookup[sha]].append({'job':folder.name,'receipt':str(result),'map':str(map_file),'original':str(folder/'original.png'),'sha256':sha,'mtime_ns':result.stat().st_mtime_ns,'rows':len(data.get('rows',[]))})
 selected=[]
 for idx,options in sorted(all_matches.items()):
  latest=max(options,key=lambda x:(x['mtime_ns'],x['job']));latest.update(index=idx,matching_successful_runs=len(options));selected.append(latest)
 OUT.write_text(json.dumps({'criteria':'status=ok, math_match=true, ocr_validation_status=consistent, ocr_user_action_required=false; matching input SHA256; latest successful run selected','results':selected},ensure_ascii=False,indent=2),encoding='utf8')
 print('unique successful inputs:',len(selected),'indices:',[x['index'] for x in selected])
if __name__=='__main__':main()
