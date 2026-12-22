from .iq_advisor import advisor_html
from .iq_readiness import readiness_html
from .iq_metrics import metrics_html
"""Offline beginner-friendly report; no extra dependencies."""
from html import escape
from .iq_adaptive import adaptive_html
from datetime import datetime

ACTIONS = {
 'SET_BASELINE':'Установите исходную точку наблюдения',
 'COLLECT':'Продолжайте обычную обработку чеков',
 'CHECK_DATA':'Проверьте файлы обучающих данных',
 'CHECK_AND_TRAIN':'Проверьте данные и рассмотрите экспериментальное обучение',
 'KEEP_ACTIVE':'Оставьте действующую модель',
 'REVIEW_CANDIDATE':'Проверьте новую модель перед принятием',
}

def progress(data, previous, min_new, min_hard):
    new = None if previous is None else {k:v for k,v in data['samples'].items() if k not in previous}
    return {'new':None if new is None else len(new), 'hard':None if new is None else sum(v=='HARD' for v in new.values()), 'min_new':min_new,'min_hard':min_hard,'confirmed_cnn_errors':None}

def health_html(h):
    e=lambda x:escape(str(x))
    c=h['counts']; n=c.get('attempts',0); rate=h['rate']
    status={'NORMAL':'Работает в пределах заданных порогов','ATTENTION':'Требует внимания','INSUFFICIENT':'Недостаточно данных для оценки стабильности'}[h['status']]
    color={'NORMAL':'#15803d','ATTENTION':'#b45309','INSUFFICIENT':'#52606d'}[h['status']]
    tech='Есть зарегистрированные технические ошибки' if c.get('technical_error') else ('Есть подтверждение работы маршрута' if c.get('supported') else 'Пока нет подтверждения успешной работы маршрута')
    rate_text='Нет данных' if rate is None else f'{rate:.1%} ({c.get("supported",0)} из {n})'
    bar='' if rate is None else f'<progress value="{rate}" max="1"></progress>'
    ms=h['median_route_ms']; timing='Нет данных' if ms is None else f'{ms:.1f} мс (замеров: {h["timing_count"]})'
    labels={'attempts':'Попытки для оценки (без обрезанных)', 'input_cropped':'INPUT_CROPPED — исключены из оценки','supported':'Сетка поддержана геометрией','fallback':'Переход на резервный маршрут','partial':'Только видимая часть сетки','technical_error':'Техническая ошибка маршрута','invalid_bounds':'Некорректный выход CNN','unknown_state':'Неизвестное состояние','cache':'Повторы из кеша (исключены)','not_observed':'Нет признака запуска CNN','unobserved_errors':'Задания с error.json без receipt.json','read_errors':'Ошибки чтения'}
    rows=''.join(f'<tr><td>{label}</td><td>{c.get(key,0)}</td></tr>' for key,label in labels.items())
    issues=''.join(f'<tr><td>{e(i["job"])}</td><td>{e(i["kind"])}</td><td>{e(i["reason"])}</td></tr>' for i in h['issues'][:50])
    detail=f'<details><summary>Проблемные задания (до 50 из {len(h["issues"])})</summary><table>{issues}</table></details>' if issues else ''
    detail += '<details><summary>Обрезанные фотографии (не для обучения)</summary><ul>'+''.join(f'<li>{e(j)}</li>' for j in h["cropped_jobs"][:50])+'</ul></details>' if h["cropped_jobs"] else ""
    return f'<section><h2>Состояние CNN</h2><h3 style="color:{color}">{status}</h3><p>{tech}</p><p><b>Успешность маршрута CNN: {rate_text}</b></p>{bar}<p>Медианное время маршрута: <b>{timing}</b>. Включает геометрию, не чистое время CNN.</p><p>Предварительный порог успешности: {h["min_success"]:.0%}. Это не точность CNN и не доказательство стабильности во времени.</p><table>{rows}</table>{detail}<p>Ошибки OCR не считаются ошибками CNN. История может содержать разные версии модели; задания без сохранённой диагностики не входят в процент.</p></section>'



def dashboard(r):
    e=lambda x:escape(str(x))
    h=r['health']; c=h['counts']; p=r['progress']; d=r['data']; rate=h['rate']; ms=h['median_route_ms']
    cards=[('Успешность маршрута','Нет данных' if rate is None else f'{rate:.1%}', 'Не точность CNN'),('Медиана маршрута','Нет данных' if ms is None else f'{ms:.1f} мс','Включает геометрию'),('Технические ошибки',c.get('technical_error',0),'Только маршрут CNN'),('Обрезанные кадры',c.get('input_cropped',0),'Исключены из оценки')]
    kpis=''.join(f'<div class="kpi"><span>{e(a)}</span><strong>{e(b)}</strong><span>{e(z)}</span></div>' for a,b,z in cards)
    meters=''
    for label,n,t in [('Новые кандидаты',p['new'],p['min_new']),('Новые HARD',p['hard'],p['min_hard'])]:
        if n is None or not t: meters+=f'<p>{e(label)}: нет данных</p>'; continue
        meters+=f'<div class="meter"><div><b>{e(label)}</b><b>{n} / {t}</b></div><progress value="{min(n,t)}" max="{t}" aria-label="{e(label)}"></progress><small>До порога: {max(0,t-n)}</small></div>'
    colors=['#22a06b','#d97706','#64748b','#8b5cf6','#0ea5e9','#ec4899','#94a3b8']
    keys=['SILVER','HARD','REJECTED','INPUT_CROPPED','PENDING','EDITED','DUPLICATE_ACCEPTED']; counts=[d['counts'].get(k,0) for k in keys]; total=sum(counts); pos=0; stops=[]; legend=[]
    for k,n,color in zip(keys,counts,colors):
        if n and total:
            end=pos+100*n/total; stops.append(f'{color} {pos:.6f}% {end:.6f}%'); pos=end
        if n: legend.append(f'<span><i class="dot" style="background:{color}"></i>{e(k)}: {n}</span>')
    bg='conic-gradient('+','.join(stops)+')' if stops else 'var(--track)'
    return f'<div class="kpis">{kpis}</div><div class="overview"><section><h2>Накопление данных</h2>{meters}<small>Пороги не гарантируют улучшение модели.</small></section><section><h2>Распределение заданий</h2><div class="donut" style="background:{bg}" role="img" aria-label="Распределение категорий"><b>{total}</b></div><div class="legend">{"".join(legend) or "Нет данных"}</div><small>Сумма категорий отбора.</small></section></div>'

def render(r):
    e=lambda x:escape(str(x))
    d=r['data']; p=r['progress']; c=d['counts']; code=r['decision']
    def bar(label,n,target):
        if n is None: return f'<p>{e(label)}: неизвестно — нет исходной точки.</p>'
        return f'<p><b>{e(label)}: {n} / {target}</b><br><progress value="{min(n,target)}" max="{target}"></progress><br>До порога: {max(0,target-n)}</p>'
    next_steps={
      'SET_BASELINE':'Если список предыдущего обучения неизвестен, сохраните копию текущего iq_report.json под именем iq_baseline.json в той же папке. Это начало наблюдения, а не история обучения.',
      'COLLECT':'Ничего не обучайте сейчас. Обрабатывайте чеки как обычно и повторите запуск контроллера после появления новых данных.',
      'CHECK_DATA':'Перед обучением устраните перечисленные ниже ошибки файлов и повторите запуск.',
      'CHECK_AND_TRAIN':'Проверьте разметку фильтром GridLocator V11. Обучайте только экспериментальную модель. Сравните её с действующей на независимых фотографиях.',
      'KEEP_ACTIVE':'Не заменяйте рабочую модель. Изучите результаты сравнения.',
      'REVIEW_CANDIDATE':'Проверьте независимость теста и полный процесс построения сетки. Решение о замене принимайте вручную.'}
    if r['health']['status']=='ATTENTION':
        next_steps[code] += ' Дополнительно изучите проблемные задания в разделе состояния CNN.'
    comparison=r.get('comparison'); comp='<p>Не проводилось. Реальная точность CNN пока неизвестна.</p>'
    if comparison is not None:
        comp='<table>'+''.join(f'<tr><td>{e(label)}</td><td>{e(comparison[key])}</td></tr>' for label,key in [('Тестовых фотографий','n'),('Исправлено ошибок','improved'),('Новых ошибок','regressed'),('Старая CNN, медиана мс','active_ms'),('Новая CNN, медиана мс','candidate_ms')])+'</table><p>Измеряется только ONNX inference, не весь процесс обработки.</p>'
    rows=''.join(f'<tr><td>{e(label)}</td><td>{c.get(key,0)}</td><td>{e(desc)}</td></tr>' for key,label,desc in [('INPUT_CROPPED','INPUT_CROPPED','Исключены из обучения по диагностике кадра'),('SILVER','SILVER','Кандидаты обычного качества, не ручная проверка'),('HARD','HARD','Сложный или альтернативный маршрут; не доказанная ошибка CNN'),('REJECTED','REJECTED','Отклонённые примеры'),('PENDING','PENDING','Нет результата отбора'),('EDITED','EDITED','Чеки с ручными правками, исключены'),('DUPLICATE_ACCEPTED','Повторные кандидаты','Не учитываются повторно')])
    errors=''.join(f'<li>{e(x)}</li>' for x in d['errors']) or '<li>Ошибок чтения не обнаружено.</li>'
    details=lambda obj: ''.join(f'<li>{e(k)}: {e(v)}</li>' for k,v in obj.items()) or '<li>Нет данных</li>'
    return f'''<!doctype html><html lang="ru"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>CNN IQ Controller V10</title><style>*{{box-sizing:border-box}} :root{{color-scheme:light;--bg:#eef2f8;--card:#fff;--ink:#17243b;--muted:#607089;--line:#dce4ef;--track:#e4eaf3;--blue:#2563eb}} :root[data-theme=dark]{{color-scheme:dark;--bg:#101827;--card:#192438;--ink:#edf3ff;--muted:#a9b8ce;--line:#34435b;--track:#35435a;--blue:#60a5fa}} body{{font:15px/1.55 system-ui,sans-serif;background:var(--bg);color:var(--ink);max-width:1180px;margin:30px auto;padding:0 20px}} section{{background:var(--card);padding:24px;margin:16px 0;border:1px solid var(--line);border-radius:18px;box-shadow:0 4px 18px #00000008}} h1,h2,h3{{line-height:1.25}} h1{{font-size:clamp(25px,4vw,38px);margin:0}} h2{{font-size:21px;margin-top:0}} h3{{font-size:17px}} small,caption{{color:var(--muted)}} code{{overflow-wrap:anywhere}} table{{border-collapse:collapse;width:100%;overflow-wrap:anywhere}} td,th{{padding:11px 8px;border-bottom:1px solid var(--line);text-align:left}} th{{color:var(--muted)}} details{{border:1px solid var(--line);border-radius:10px;padding:12px;margin:10px 0}} summary{{cursor:pointer;font-weight:600}} progress{{appearance:none;width:100%;height:13px;border:0;border-radius:99px;background:var(--track);overflow:hidden;accent-color:var(--blue)}} progress::-webkit-progress-bar{{background:var(--track);border-radius:99px}} progress::-webkit-progress-value{{background:linear-gradient(90deg,#2563eb,#38bdf8);border-radius:99px;animation:grow .7s ease-out}} progress::-moz-progress-bar{{background:#2563eb;border-radius:99px}} @keyframes grow{{from{{transform:scaleX(0);transform-origin:left}}to{{transform:scaleX(1)}}}} @media(prefers-reduced-motion:reduce){{*{{animation:none!important}}}} .top{{display:flex;justify-content:space-between;align-items:center;gap:12px;flex-wrap:wrap}} button{{background:var(--card);color:var(--ink);border:1px solid var(--line);border-radius:10px;padding:10px 15px;cursor:pointer}} .kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:20px 0}} .kpi{{background:var(--card);border:1px solid var(--line);border-radius:16px;padding:18px}} .kpi strong{{display:block;font-size:30px;letter-spacing:-1px;color:var(--blue)}} .kpi span{{color:var(--muted);font-size:13px}} .overview{{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,340px),1fr));gap:16px}} .overview section{{margin:0}} .meter{{margin:16px 0}} .meter div{{display:flex;justify-content:space-between;gap:8px}} .donut{{width:150px;height:150px;border-radius:50%;display:grid;place-items:center;margin:10px auto}} .donut b{{display:grid;place-items:center;background:var(--card);width:112px;height:112px;border-radius:50%;font-size:27px}} .legend{{display:flex;gap:10px;flex-wrap:wrap;justify-content:center;font-size:13px}} .dot{{display:inline-block;width:10px;height:10px;border-radius:50%;margin-right:5px}} nav{{display:flex;gap:12px;flex-wrap:wrap;margin:20px 0}} a{{color:var(--blue)}} @media(max-width:600px){{body{{padding:0 10px}}section{{padding:15px}}td,th{{padding:7px 4px;font-size:13px}}}} @media print{{button,nav{{display:none}}section{{break-inside:avoid;box-shadow:none}}}}</style><div class="top"><h1>CNN IQ Controller V10</h1><button type="button" onclick="document.documentElement.dataset.theme=document.documentElement.dataset.theme==='dark'?'light':'dark'">Светлая / тёмная тема</button></div><small>Отчёт: {e(datetime.now().isoformat(timespec='seconds'))} · Не изменяет рабочую модель</small>{dashboard(r)}{advisor_html(r['advisor'])}{readiness_html(r['readiness'])}{health_html(r['health'])}{metrics_html(r['metrics'])}{adaptive_html(r['adaptive'])}<section><h2>Что делать сейчас</h2><h3>{e(ACTIONS[code])}</h3><p>{e(r['reason'])}</p><p><b>Следующее действие:</b> {e(next_steps[code])}</p><small>Код решения: {e(code)}</small></section><section><h2>Готовность к обучению</h2>{bar('Новые уникальные кандидаты',p['new'],p['min_new'])}{bar('Новые HARD-кандидаты',p['hard'],p['min_hard'])}<p>Оба порога нужны для рекомендации обучения. Это предварительные правила, не прогноз улучшения качества.</p><small>Исходная точка: {e(r.get('baseline') or 'не установлена')}</small></section><section><h2>Накопленные данные</h2><p>Заданий: <b>{d['jobs']}</b> · Уникальных кандидатов: <b>{len(d['samples'])}</b></p><table><tr><th>Категория</th><th>Количество</th><th>Что означает</th></tr>{rows}</table><h3>Причины отклонения</h3><ul>{details(d['reasons'])}</ul><h3>Маршруты обработки кандидатов</h3><ul>{details(d['routes'])}</ul></section><section><h2>Качество CNN</h2><p>Подтверждённые ошибки CNN: <b>неизвестно</b>. Ошибки OCR, HARD и отклонения коллектора не доказывают ошибку CNN. Для оценки нужны независимые размеченные фотографии.</p>{comp}</section><section><h2>Диагностика файлов</h2><ul>{errors}</ul><p>Отчёт не запускает обучение и не меняет веса.</p><code>python -m App.train.iq_controller</code></section></html>'''
