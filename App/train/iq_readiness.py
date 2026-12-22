"""Read-only readiness checks; optional V11 filter verification, no training."""
import ast
import hashlib
from html import escape

def inspect_readiness(root, dataset, report, verify=False):
    checks=[]
    def add(label,state,note): checks.append(dict(label=label,state=state,note=note))
    trainer=root/'App/train/fastestdet.py'; active=root/'models/fastest_grid.onnx'
    flags=set(); source=''; parsed=False
    try:
        source=trainer.read_text(encoding='utf-8-sig'); tree=ast.parse(source); parsed=True
        flags={a.value for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='add_argument' for a in n.args if isinstance(a,ast.Constant) and isinstance(a.value,str)}
    except (OSError,SyntaxError,UnicodeError): pass
    add('Тренировочный скрипт','OK' if parsed else 'FAIL','Синтаксис проверен; запуск обучения не выполнялся.')
    paths=[]
    for folder in (root/'models',root/'reports/fastest_training'):
        if folder.is_dir():
            paths.extend(str(x.relative_to(root)) for x in folder.rglob('*') if x.is_file() and x.suffix.lower() in ('.pt','.pth','.ckpt','.safetensors'))
    add('Обучаемые веса (checkpoint)','UNKNOWN' if paths else 'FAIL',('Найдены файлы, совместимость не проверена: '+', '.join(paths[:20])) if paths else 'В models и reports/fastest_training файлы checkpoint не найдены. ONNX не считается checkpoint.')
    resume=bool(flags & {'--resume','--checkpoint','--weights','--init-weights'})
    add('Продолжение обучения','UNKNOWN' if resume or not parsed else 'FAIL','Найдены возможные параметры загрузки; семантика не проверена.' if resume else 'Явные параметры resume/checkpoint/weights не найдены; продолжение обучения не подтверждено.')
    add('Старая обучающая выборка','UNKNOWN','Baseline контроллера не является списком предыдущего обучения. Нужен фактический состав выборки.')
    count=None; error=None
    if verify:
        try:
            from .gridlocator_filter_v11 import verified
            count=sum(1 for _ in verified(dataset))
        except Exception as exc: error=str(exc)
    add('Пригодные примеры','OK' if count is not None and count>=8 else 'FAIL' if count is not None or error else 'UNKNOWN',f'Фильтр GridLocator V11: {count}; ориентир 8 (дефолт изученного тренера). Это не ручная разметка.' if count is not None else ('Ошибка проверки: '+error if error else 'Запустите с --verify-training-data для повторной проверки фильтром V11.'))
    safe={'--verified-dataset','--output'}<=flags and 'Cannot replace active model' in source
    add('Отдельный выход модели','UNKNOWN' if safe else 'FAIL','Найдены признаки защиты рабочего ONNX в режиме verified-dataset; требуется проверка перед запуском.' if safe else 'Защита рабочего файла не подтверждена.')
    backups=[]
    if active.is_file():
        try:
            digest=hashlib.sha256(active.read_bytes()).digest()
            for x in active.parent.glob('*'):
                if x!=active and x.is_file() and ('.onnx' in x.name.lower() or 'backup' in x.name.lower()):
                    if x.stat().st_size==active.stat().st_size and hashlib.sha256(x.read_bytes()).digest()==digest: backups.append(x.name)
        except OSError: pass
    add('Резервная копия рабочего ONNX','OK' if backups else 'UNKNOWN','Совпадение SHA-256: '+', '.join(backups) if backups else 'Идентичная копия в models не найдена; другие каталоги не проверены.')
    return dict(checks=checks,verified_count=count,confirmed=sum(x['state']=='OK' for x in checks),total=len(checks))

def readiness_html(r):
    e=lambda x:escape(str(x)); labels={'OK':'Проверено','FAIL':'Требует внимания','UNKNOWN':'Не подтверждено'}
    rows=''.join(f'<tr><td>{e(x["label"])}</td><td>{labels[x["state"]]}</td><td>{e(x["note"])}</td></tr>' for x in r['checks'])
    return f'<section><h2>Техническая готовность к обучению</h2><h3>Безопасное дообучение пока не подтверждено</h3><p>Проверенные условия: {r["confirmed"]} / {r["total"]}</p><progress value="{r["confirmed"]}" max="{r["total"]}"></progress><p>Это число проверок, не вероятность успеха. Обучение не запускается.</p><table>{rows}</table></section>'
