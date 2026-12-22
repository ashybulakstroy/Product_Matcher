"""Evaluate six internet models once on eligible cases without saved predictions."""
import json,os
from pathlib import Path
import benchmark_structure_candidates as b
ROOT=Path(__file__).resolve().parent.parent
refs=json.loads((ROOT/'reports/успешные_результаты_18_индекс.json').read_text(encoding='utf8'))['results']
old=json.loads((ROOT/'reports/модели_структуры_данные.json').read_text(encoding='utf8'))
already={x['index'] for x in old['images']}
b.CASES=[x['index'] for x in refs if x['index'] not in already]
b.OUT=ROOT/'reports/модели_дополнительные_эталонные_чеки.json'
b.TEMP=Path(os.environ['TEMP'])/'grid_structure_reference_extra'
if __name__=='__main__':b.main()
