"""Manual IQ controller. No automatic training or deployment."""
import argparse
import json
from pathlib import Path
from .iq_data_analysis import analyze
from .iq_model_comparison import compare
from .iq_html_report import render, progress, ACTIONS
from .iq_health import analyze_health
from .iq_adaptive import analyze_adaptive
from .iq_metrics import collect
from .iq_advisor import advise
from .iq_readiness import inspect_readiness


def decide(data, min_new=10, min_hard=3, previous=None, comparison=None):
    if comparison is not None:
        if comparison['regressed'] or comparison['candidate_ms'] > comparison['active_ms']*1.10:
            return 'KEEP_ACTIVE', 'Есть регрессия качества или рост медианы CPU более 10%.'
        if comparison['improved']:
            return 'REVIEW_CANDIDATE', 'Есть улучшения без выявленной регрессии; нужна проверка независимости выборки и полного пайплайна.'
        return 'KEEP_ACTIVE', 'Улучшение не обнаружено.'
    if data['errors']:
        return 'CHECK_DATA', 'Есть повреждённые или неполные артефакты.'
    if previous is None:
        return 'SET_BASELINE', 'Нет списка примеров предыдущего обучения; сначала установите исходную точку.'
    new={k:v for k,v in data['samples'].items() if k not in previous}
    hard=sum(v=='HARD' for v in new.values())
    if len(new)>=min_new and hard>=min_hard:
        return 'CHECK_AND_TRAIN', 'Накопились новые кандидаты; перепроверьте фильтр GridLocator V11 и рассмотрите экспериментальное обучение.'
    return 'COLLECT', 'Порог новых кандидатов пока не достигнут. Отказы OCR сами по себе не доказывают ошибку CNN.'


def main():
    from App.config import ROOT, output_directory
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=output_directory())
    p.add_argument('--baseline',type=Path)
    p.add_argument('--min-new',type=int,default=10); p.add_argument('--min-hard',type=int,default=3)
    p.add_argument('--candidate',type=Path); p.add_argument('--test-manifest',type=Path)
    p.add_argument('--report',type=Path,default=ROOT/'reports/fastest_training/iq_report.json')
    p.add_argument('--health-min-observations',type=int,default=30)
    p.add_argument('--health-min-success',type=float,default=.95)
    p.add_argument("--accuracy-manifest",type=Path)
    p.add_argument("--verify-training-data", action="store_true")
    a=p.parse_args()
    if a.health_min_observations<1 or not 0<a.health_min_success<=1: p.error('invalid health thresholds')
    if not a.dataset.is_dir() or min(a.min_new,a.min_hard)<1: p.error('invalid dataset or thresholds')
    if bool(a.candidate)!=bool(a.test_manifest): p.error('candidate and test manifest required together')
    data=analyze(a.dataset)
    previous=None
    baseline = a.baseline or a.report.with_name('iq_baseline.json')
    if a.baseline or baseline.exists():
        try:
            previous=json.loads(baseline.read_text(encoding='utf-8'))['data']['samples']
            if not isinstance(previous, dict): raise ValueError('samples must be a dictionary')
        except (OSError, ValueError, KeyError, TypeError) as exc:
            p.error(f'Не удалось прочитать исходную точку {baseline}: {exc}')
    result=compare(ROOT/'models/fastest_grid.onnx',a.candidate,a.test_manifest) if a.candidate else None
    code,reason=decide(data,a.min_new,a.min_hard,previous,result)
    report=dict(decision=code,reason=reason,data=data,comparison=result,thresholds=dict(min_new=a.min_new,min_hard=a.min_hard))
    report['health']=analyze_health(a.dataset,a.health_min_observations,a.health_min_success)
    report['metrics']=collect(a.dataset,ROOT/'models/fastest_grid.onnx',a.accuracy_manifest,a.report.with_name('iq_accuracy_history.json'))
    if report['health']['status']=='NORMAL' and report['metrics']['unique']['unique']<a.health_min_observations:
        report['health']['status']='INSUFFICIENT'
    report['adaptive']=analyze_adaptive(report['health'],data,report['metrics']['unique']['unique'])
    report['metrics']['min_observations']=a.health_min_observations
    report['progress']=progress(data, previous, a.min_new, a.min_hard)
    report['baseline']=str(baseline) if previous is not None else None
    report['action']=ACTIONS[code]
    report['advisor']=advise(report, ROOT)
    report['readiness']=inspect_readiness(ROOT,a.dataset,report,a.verify_training_data)
    a.report.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.report.with_suffix(a.report.suffix+'.tmp'); tmp.write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8'); tmp.replace(a.report)
    html=a.report.with_suffix('.html')
    temp=html.with_suffix('.html.tmp'); temp.write_text(render(report),encoding='utf-8'); temp.replace(html)
    print(ACTIONS[code]); print(reason); print(html.resolve())

if __name__=='__main__': main()
