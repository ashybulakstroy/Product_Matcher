"""Conservative advisory rules; no training or inference on the normal path."""
from html import escape
from importlib.util import find_spec


def advise(report, root):
    p=report['progress']; d=report['data']; h=report['health']; c=h['counts']
    n=p['new']; hard=p['hard']; issues=sum(c.get(k,0) for k in ('fallback','partial','invalid_bounds'))
    checks=[]
    def check(label, state, note): checks.append(dict(label=label,state=state,note=note))
    model=root/'models/fastest_grid.onnx'
    check('Файл рабочей CNN','OK' if model.is_file() and model.stat().st_size else 'FAIL','Наличие файла, не проверка ONNX-инференса.')
    for name,label in [('fastestdet.py','Скрипт обучения'),('collector.py','Коллектор')]:
        check(label,'OK' if (root/'App/train'/name).is_file() else 'FAIL','Проверено только наличие файла.')
    for module in ('onnxruntime','torch'):
        check(module,'OK' if find_spec(module) else 'FAIL','Проверена доступность модуля, не его запуск.')
    check('Чтение данных','FAIL' if d['errors'] or c.get('read_errors') else 'OK','По результатам текущего отчёта.')
    check('Исходная точка','OK' if report.get('baseline') else 'FAIL','Не является списком фактического обучения.')
    for label,note in [('Продолжение обучения','Нужен совместимый checkpoint и поддержка загрузки весов.'),('Резервная копия','Не проверена пригодность резервной копии.'),('Старые обучающие данные','Не подтверждён состав предыдущей выборки.'),('Разметка и разнообразие','Кандидаты SILVER/HARD не являются проверенной разметкой.')]: check(label,'UNKNOWN',note)
    if any(x['state']=='FAIL' for x in checks) or c.get('technical_error'):
        action='Сначала устранить технические проблемы'; reason='Обучение не исправляет ошибки инфраструктуры.'
    elif issues:
        action='Проверить проблемные рамки'; reason=f'Зарегистрировано {issues} подозрительных случаев маршрута. Это не подтверждённые ошибки CNN.'
    elif n is None:
        action='Установить исходную точку'; reason='Нельзя определить количество новых кандидатов.'
    elif n>=p['min_new'] and hard>=p['min_hard']:
        action='Проверить готовность к экспериментальному обучению'; reason='Оба предварительных порога достигнуты; качество данных ещё не подтверждено.'
    elif n>=p['min_new']:
        action='Проверить полезность новых кандидатов'; reason='Порог количества достигнут, но сложных кандидатов мало. Не нужно искусственно создавать ошибки.'
    else:
        action='Продолжать эксплуатацию'; reason='Новых кандидатов пока мало; оснований для обучения не выявлено.'
    risks=[('Недостаток новых данных','Повышенный' if n is not None and n<p['min_new'] else 'Не определён','Количество кандидатов не равно количеству проверенных примеров.'),('Потеря старых навыков','Не определён','Состав старой выборки и checkpoint не проверены.'),('Ошибочная разметка','Не определён','Требуется проверка кандидатов.'),('Переобучение и однообразие','Не определён','Нет достаточных сведений о разнообразии и истории обучения.')]
    return dict(action=action,reason=reason,checks=checks,risks=risks,strategy=['Сохранить действующую архитектуру и рабочий ONNX.','Если доступен совместимый checkpoint, рассмотреть дообучение с добавлением проверенных новых и старых примеров.','Если checkpoint отсутствует, сначала проверить возможности тренировочного скрипта; не считать ONNX тренировочным checkpoint.','Не назначать learning rate и число эпох без сведений о предыдущем обучении.','Сохранять экспериментальные веса отдельно; не заменять рабочую модель без проверки качества и CPU.'])


def advisor_html(a):
    e=lambda x:escape(str(x))
    labels={'OK':'Проверено (ограниченно)','FAIL':'Требует внимания','UNKNOWN':'Не проверено'}
    checks=''.join(f'<tr><td>{e(x["label"])}</td><td>{labels[x["state"]]}</td><td>{e(x["note"])}</td></tr>' for x in a['checks'])
    risks=''.join(f'<tr><td>{e(k)}</td><td>{e(v)}</td><td>{e(note)}</td></tr>' for k,v,note in a['risks'])
    strategy=''.join(f'<li>{e(x)}</li>' for x in a['strategy'])
    return f'<section><h2>Советник по обучению CNN</h2><h3>{e(a["action"])}</h3><p>{e(a["reason"])}</p><p>Это дополнительная рекомендация, не разрешение на обучение или замену модели.</p><details><summary>Как обучать (условная стратегия)</summary><ol>{strategy}</ol></details><details><summary>Риски обучения</summary><table>{risks}</table><p>Оценки по правилам, не вероятности.</p></details><details><summary>Самодиагностика инфраструктуры</summary><table>{checks}</table></details></section>'
