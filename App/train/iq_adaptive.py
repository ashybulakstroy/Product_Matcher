"""Conservative adaptive analysis of existing route observations."""
from collections import Counter
from html import escape

def analyze_adaptive(health, data, unique):
    c=health['counts']; n=unique
    # Unique candidate count is not the number of unique CNN observations.
    mode=next(label for limit,label in [(1,'Ожидание данных'),(10,'Первичная диагностика'),(30,'Предварительный анализ'),(100,'Расширенный анализ'),(300,'Поиск закономерностей'),(float('inf'),'Углублённый анализ')] if n<limit)
    groups=Counter(i['kind'] for i in health['issues'])
    advice={'technical_error':'Проверить запуск модели и текст ошибки; не обучать до устранения технической причины.', 'invalid_bounds':'Проверить координаты на исходном фото и вручную подтвердить правильную рамку.', 'fallback':'Сравнить рамку CNN с резервным результатом; сохранить только после проверки разметки.', 'partial':'Проверить, не обрезаны ли границы товарной таблицы.', 'unknown_state':'Проверить диагностику геометрии.', 'read_error':'Исправить чтение файла; это не обучающий пример.'}
    issues=[dict(i,action=advice.get(i['kind'],'Проверить исходную диагностику.')) for i in health['issues']]
    return dict(mode=mode, observations=n, unique_observations=unique, unique_candidates=len(data['samples']), groups=dict(groups), issues=issues, confirmed_accuracy=None, diversity=None)

def adaptive_html(a):
    e=lambda x:escape(str(x))
    n=a['observations']; rows=''.join(f'<tr><td>{e(i["job"])}</td><td>{e(i["reason"])}</td><td>{e(i["action"])}</td></tr>' for i in a['issues'][:50])
    groups=''.join(f'<li>{e(k)}: {v}</li>' for k,v in a['groups'].items()) or '<li>Нет зарегистрированных проблем в наблюдаемой диагностике.</li>'
    return f"""<section><h2>Адаптивная оценка</h2><h3>{e(a['mode'])}</h3><p>Различных входных файлов: {n}. Уникальных обучающих кандидатов: {a['unique_candidates']}.</p><h3>Что проверить</h3><ul>{groups}</ul><table><tr><th>Задание</th><th>Причина</th><th>Действие</th></tr>{rows}</table><p>Показано до 50 случаев из {len(a['issues'])}.</p><h3>Какие данные собирать</h3><p>Приоритет — фотографии с проверенной неправильной рамкой CNN и правильной ручной разметкой. Не считать ошибки OCR ошибками CNN. При отсутствии проблем собирать разнообразные фотографии.</p><p>Разнообразие (изгиб, освещение, открытая сетка): неизвестно, надёжных меток нет. Подтверждённая точность: неизвестна без независимой разметки.</p></section>"""
