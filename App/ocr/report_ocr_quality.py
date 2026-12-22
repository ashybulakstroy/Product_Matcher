"""Offline numeric crop review. Can also render an existing quality.json."""
import json
import sys
from html import escape
from pathlib import Path
from collections import Counter

LABELS = {'match':'Совпало сразу','recovered':'Совпало после повторного OCR','mismatch':'Сумма расходится','incomplete':'Не все числа прочитаны',
          'grid_not_confident':'Ненадёжная сетка','grid_visible_part_only':'Видна часть чека',
          'no_footer':'Нет области итога','unsupported_layout':'Другой формат','error':'Ошибка OCR'}


def render(out):
    results=json.loads((out/'quality.json').read_text(encoding='utf8'))
    counts=Counter(r.get('final_status',r['status']) for r in results)
    matched=counts['match']+counts['recovered']
    checked=matched+counts['incomplete']+counts['mismatch']
    body=['''<!doctype html><html lang="ru"><meta charset="utf-8"><title>Проверка OCR</title>
    <meta name="viewport" content="width=device-width,initial-scale=1">
    <style>body{max-width:1080px;margin:auto;padding:20px;background:#eff3f6;color:#182d40;font:16px/1.5 system-ui}
    details{background:white;margin:10px 0;padding:14px;border-radius:10px;overflow:auto}
    summary{cursor:pointer;font-weight:600}select,input{padding:8px;margin:5px}img{vertical-align:middle;max-height:110px;max-width:260px}
    td,th{text-align:left;padding:7px;border-bottom:1px solid #ddd}table{width:100%}b{color:#9d280d}small{color:#536579}</style>
    <h1>Проверка цифр после нарезки сетки</h1>''']
    body.append(f"<h2>Совпало {matched} из {checked} · Всего фото {len(results)}</h2>")
    body.append(f"<p>Сразу {counts['match']} · После повторного OCR ещё {counts['recovered']}. "
                "Второй проход использует те же вырезки. Итог перечитывается только при ошибке разбора. Принимается только единственный согласованный набор чисел.</p>")
    body.append('''<p>Сумма произведений количества и цены по всем строкам, включая НДС, сверяется с отдельно прочитанным итогом. Допуск 0,01. Совпадение не гарантирует точность каждой цифры. При скрытой шапке проверяем с первого товара.</p>
    <p>НДС проверяется отдельно по подписи последней строки. Если ставка не прочитана, OCR2 по умолчанию использует 16%. Допуск 1. В таблице под каждой вырезкой показан ответ OCR и уверенность модели.</p>
    <select id="status"><option value="">Все результаты</option>''')
    for s,n in counts.items():
        body.append(f'<option value="{escape(s)}">{escape(LABELS.get(s,s))} · {n}</option>')
    body.append('</select><input id="search" placeholder="Номер или путь к фото">')
    for r in sorted(results,key=lambda r:r['status']=='match'):
        def img(key):
            if key not in r['crops']:
                return 'Нет области'
            return '<img loading="lazy" alt="Вырезка" src="data:image/png;base64,'+r['crops'][key]+'">'
        def val(v):
            return escape(str(v)) if v is not None and v!='' else '<b>пусто</b>'
        s=r.get('final_status',r['status'])
        retry=r.get('second_pass') or {}
        thermal=r.get('thermal') or {}
        adaptive={}
        for item in retry.get('adaptive',[]):
            adaptive.setdefault((item['row_id'],item['field']),[]).append(
                f"{item['margin']} пикс. → {val(item['text'])}")
        review=retry.get('price_review') or {}
        e5=review.get('tesseract') or {}
        price_reads={}
        for item in thermal.get('prices',[]):
            ranks=' / '.join(map(str,item['templates']))
            price_reads.setdefault(item['row_id'],[]).append(
                f"Термопечать · CNN {val(item['text'])} · позиция {item['index']+1} слева · шаблоны {ranks}")
        for item in review.get('observations',[]):
            price_reads.setdefault(item['row_id'],[]).append('Без ₸ '+val(item['text']))
        for item in e5.get('candidates',[]):
            price_reads.setdefault(item['row_id'],[]).append('Tesseract '+val(item['text']))
        verified=retry.get('verified',{})
        selected={row['row_id']:row for row in verified.get('rows',[])}
        reread={row['row_id']:row for row in retry.get('rows',[])}
        warning={'not_confident':' · Проверить восстановленную сетку',
                 'visible_part_only':' · Край кадра'}.get(r.get('grid_state'),'')
        if thermal:
            warning+=' · Полоса термопечати'
        body.append(f"""<details data-s="{escape(s)}"><summary>№{r['id']} · {escape(LABELS.get(s,s))}{warning} · {escape(Path(r['file']).name)}</summary><small>{escape(r['file'])}</small>""")
        if warning and r.get('reasons'):
            body.append('<p>'+escape(', '.join(r.get('reasons') or []))+'</p>')
        if thermal:
            body.append(f"<p>Возможный дефект термопечати на {thermal['x']/thermal['width']:.1%} ширины цены от левого края. "
                        f"Проверено разделителей — {thermal['rules']}. Варианты показаны для проверки.</p>")
            foot=thermal.get('footer')
            if foot:
                body.append(f"<p>Итог · цифра №{abs(foot['position'])} справа до запятой. "
                            f"OCR {val(foot['observed'])} · шаблон {foot['digits'][0]}. Итог по шаблону не меняется.</p>")
            if retry.get('before_thermal'):
                body.append(f"<p>До проверки термопечати — {val(retry['before_thermal'])}. После — {val(retry['status'])}.</p>")
        if r.get('header_rows')==0:
            body.append('<p>Шапка скрыта. Строка 0 включена в расчёт.</p>')
        if r.get('preview'):
            body.append(f"""<p>Ячейки выпрямлены без отступов. Ошибка OCR или суммы сама по себе не доказывает дефект сетки. Проверьте охват товаров и пересечения линий с цифрами.</p>
            <figure><figcaption>Красный — Grid Maker, исходные границы ячеек и суммы. Нажмите на фото для увеличения.</figcaption>
            <img loading="lazy" alt="Исходное фото с готовой сеткой" style="max-height:none;max-width:100%;cursor:zoom-in"
            onclick="this.style.maxWidth=this.style.maxWidth==='100%'?'none':'100%'" src="data:image/jpeg;base64,{r['preview']}"></figure>""")
        if 'rows' in r:
            if retry:
                body.append(f"<p>Первый проход — {escape(LABELS[r['status']])}. Второй проход — {val(retry['status'])}.</p>")
                if verified:
                    body.append(f"<p>Принятый итог {val(verified['total'])} · Повторный расчёт {val(verified['computed_total'])} · НДС {val(verified['vat']['status'])}</p>")
                if adaptive:
                    body.append('<p>Адаптивный поиск цифр. Ширина маски указана для поиска области текста. OCR читает исходные пиксели.</p>')
                    if (0,'total') in adaptive:
                        body.append('<p>Итог · '+' · '.join(adaptive[0,'total'])+'</p>')
                if retry.get('error') or retry.get('errors'):
                    body.append(val(retry.get('error') or retry['errors']))
                if review:
                    body.append(f"<p>Дополнительная проверка цен · Tesseract {val(e5.get('status'))}. "
                                "В таблице показаны варианты чтения. Принятые значения отмечены отдельно.</p>")
                    if e5.get('error'):
                        body.append(val(e5['error']))
            body.append(f"""<p>Итог на чеке {img('0_total')} {val(r['total'])} · Первый расчёт {val(r['computed'])}</p>
            <p>Последняя строка {img('0_label')} {val(r['vat_label'])} · Проверка НДС {escape(r['vat']['status'])}</p>""")
            targets={(x['row_id'],x['field']) for x in r['targets']}
            printed=any('printed_total' in row['cells'] for row in r['rows'])
            extra='<th>Сумма на чеке</th>' if printed else ''
            body.append(f'<table><tr><th>Строка</th><th>Количество</th><th>Цена</th>{extra}<th>Расчёт</th></tr>')
            for row in r['rows']:
                j=row['row_id']
                body.append(f"<tr><td>{j} "+('НДС' if row['kind']=='tax' else '')+'</td>')
                for k in (('quantity','price','printed_total') if printed else ('quantity','price')):
                    c=row['cells'][k]
                    mark='<b> Проверить</b>' if (j,k) in targets or [j,k] in r['missing'] else ''
                    more=''
                    if j in reread:
                        more+=f"<br>Поячеечно {val(reread[j]['cells'][k]['text'])}"
                    if k=='price':
                        more+=''.join('<br>'+v for v in dict.fromkeys(price_reads.get(j,[])))
                    if (j,k) in adaptive:
                        more+='<br>'+'<br>'.join(adaptive[j,k])
                    if j in selected:
                        more+=f"<br>Принято {val(selected[j]['cells'][k]['text'])}"
                    body.append(f"""<td>{img(f'{j}_{k}')}<br>{val(c['text'])} <small>{float(c['confidence'] or 0):.1%}</small>{mark}{more}</td>""")
                verdict={True:' · совпало',False:' · расходится',None:' · нет данных'}.get(row.get('printed_line_match')) if printed else ''
                after=f"<br>Принято {val(selected[j]['line_total'])}" if j in selected else ''
                body.append(f"<td>{val(row['line_total'])}{verdict}{after}</td></tr>")
            body.append('</table>')
        if r.get('error'):
            body.append(val(r['error']))
        body.append('</details>')
    body.append('''<script>const sel=document.querySelector('select'),q=document.querySelector('input');
    function filter(){for(const d of document.querySelectorAll('details'))d.hidden=(sel.value&&d.dataset.s!==sel.value)||!d.textContent.toLowerCase().includes(q.value.toLowerCase())}
    sel.onchange=q.oninput=filter</script></html>''')
    (out/'quality.html').write_text(''.join(body),encoding='utf8')


if __name__=='__main__':
    render(Path(sys.argv[1]))
