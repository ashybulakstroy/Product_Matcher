"""Review of the fixed 1,190-line corpus. Ordinals refer to the archived graph report."""
import csv
import json
from collections import Counter
from pathlib import Path

from App.invoicing.invoice_identity import duplicate_rows
from scripts.report_document_graph import build
from scripts.audit_document_graph import read, REPORT


def review():
    original, current = read(REPORT/"after.json"), read(REPORT/"unique_final.json")
    archived = build()
    assert len(original) == len(current) == 1190
    def duplicates(rows):
        return sum(len(list(duplicate_rows((r["i"],dict(name=r["name"],catalog_id=r["cid"]))
                   for r in rows if r["job"] == job))) for job in {r["job"] for r in rows})
    assert duplicates(original)==60 and duplicates(current)==0
    gaps = [row for row in archived if row[8]=="Нет выдачи"]
    risks = [row for row in archived if row[8] in ("Риск","Спорно")]
    assert len(gaps)==144 and len(risks)==90
    ocr = {2,24,30,35,37,38,40,41,106,112,117,129,137,*range(6,24),*range(25,28),*range(47,53),*range(56,78)}
    details = {}
    def note(ids, text):
        for i in ids:
            details[i]=text
    note([0,33,42,43,53,132], "Проверить количество и размер. По сходному названию нет свободной позиции на всю строку.")
    note([1,3], "Сверить тип водоотвода, размеры и материал. Желоб и лоток — разные детали.")
    note([4,54,124], "Покрытие пола. Сверить ширину и единицу продажи. Подложка не заменяет линолеум.")
    note([5,24], "Уточнить назначение и размер одежды или обуви.")
    note([28,29], "Проверить сторону открывания и габариты. Фурнитура не является дверью.")
    note([31,32], "Проверить наличие средства от грызунов нужного вида — приманки или ловушки.")
    note([34,87,127], "Нужна пустая тара. Упоминание мешка в фасовке стройматериала не подходит.")
    note([36,39,84,85], "Сверить конструкцию соединения, диаметр и резьбу. Для рекера нужно уточнение типа.")
    note([44,45,46], "Уточнить исполнение. Не использовать расширительный бак, малярный ролик или автомобильную втулку.")
    note([55], "Листовой прозрачный материал. Уточнить толщину, размер и единицу продажи.")
    note([78,79,108,142], "Трубчатый нагревательный элемент. Проверить мощность и крепление. Целый водонагреватель не подходит.")
    note([80,89,92,98,101,104,135], "Нужен унитаз. Проверить выпуск и комплектацию. Набор крепежа не подходит.")
    note([81,82,97,109,138], "Уточнить вид крепления или состав комплекта и присоединительный размер.")
    note([83,110,143], "Уточнить электротехническое исполнение. DIN-рейка, перемычка и прибор учёта не взаимозаменяемы.")
    note([86,107,118,119,120,121,122,123,125,126,136], "Сверить тип профиля или комплектующей, материал, длину и сечение.")
    note([88,90,100,102], "Душевой поддон 800×800. Нужен поддон, а не сифон или товар на палете.")
    note([91,103], "Раковина 63 см. Смеситель для раковины не подходит.")
    note([93,105], "Техническая соль 50 кг. Сверить назначение и фасовку.")
    note([94,99,116], "Напольная дорожка или коврик. Сверить размеры и материал.")
    note([95], "Проверить профиль штукатурного маяка 10 мм.")
    note([96], "Нужна СВЧ-печь. Не использовать печи отопления.")
    note([130,131], "Доводчик — отдельный механизм закрывания. Уточнить нагрузку и монтаж.")
    note([139], "Нужен труборез для полипропилена. Проверить диапазон реза 20–42 мм.")
    note([140,141], "Комплектующая горелки. Проверить тип сварки и посадку. Не заменять проволокой.")
    note([64], "Предположительно перманентный маркер. Проверить OCR и цвет.")
    note([111], "Нулевая шина по маркировке ШНИ. Сверить исполнение на фото.")
    note([113,114], "Совпали кислота, производитель и объём 30 мл.")
    note([115], "Полотно ножовки 300 мм. Проверить число штук в пачке и OCR.")
    note([128,133,134], "По группе Торгсофт это чашка на УШМ. Проверить диаметр, посадку и допустимые обороты.")
    result=[]
    for x,y,r in zip(original,current,archived,strict=True):
        assert all(x[k]==y[k] for k in ("job","i","q","a","date","snapshot"))
        changed=x["cid"]!=y["cid"]
        event="Замена" if changed else "Без изменений"
        if changed and not y["name"]:event="Потеря"
        if changed and not x["name"]:event="Новое"
        group="Прочие"
        check=""
        if r in gaps:
            group="144 пропуска"
            i=gaps.index(r)
            check=details.get(i,"Проверить повреждённое название по фото." if i in ocr else "Уточнить назначение и наличие.")
        elif r in risks:
            group="90 спорных"
            i=risks.index(r)
            check=r[9]
            if i in (12,23,24):check="Короткая резьба. Проверить диаметр, материал и конструкцию нового фитинга."
            if i==53:check="Диск для бетона, но 150 вместо 230 мм."
            if i in (58,61):check="Мощность не читается. Светильник вместо прожектора. Сверить по фото."
            if i in (14,15,16,17):check="Различается номинальный ток. Требуется проверка тока и полюсов."
        elif not y["name"]:
            check=r[8]+". "+r[9]
        if event=="Потеря":
            owners=[z["i"] for z in current if z["job"]==y["job"] and z["name"] and
                    (z["cid"]==x["cid"] or z["name"].casefold()==x["name"].casefold())]
            check="Прежний товар занят в строке "+", ".join(owners)+". Не найден свободный аналог." if owners else "Проверить распределение остатков."
        if changed and y["name"] and group=="Прочие":
            check="Сверить новый вариант, единицу и характеристики."
        if "проволок" in y["name"].lower() and changed:
            check="Сварочная проволока. Отличается назначение или способ сварки. Проверить единицы."
        if changed and y["reasons"]:
            check+=" "+" · ".join(y["reasons"][:2])
        result.append([group,event,y["project"],y["a"],y["q"],x["name"],y["name"],y["stock"] or "",y["unit"] or "",check,y["job"],y["i"]])
    return result


def main():
    rows=review()
    headers=["Выборка","Изменение","Проект","Торгсофт","Нужно","Было","Стало","Остаток","Ед.","Что проверить","Задание","№"]
    for file,subset in [("review234", [r for r in rows if r[0]!="Прочие"]),
                        ("unique_all",rows),("unique_open",[r for r in rows if not r[6] or r[0]=="90 спорных" or r[1]!="Без изменений"])]:
        with (REPORT/(file+".csv")).open("w",encoding="utf-8-sig",newline="") as out:
            w=csv.writer(out,delimiter=";")
            w.writerow(headers)
            w.writerows(subset)
    print(Counter((r[0],r[1]) for r in rows))
    template="""<!doctype html><html lang="ru"><meta charset=utf-8><meta name="viewport" content="width=device-width,initial-scale=1"><title>Уникальные позиции 1С</title>
<style>body{font:15px/1.5 system-ui;color:#16344b;background:#f5f7fa;margin:3%}header,nav{padding:16px;background:white;border-radius:12px;margin-bottom:12px}h1{margin:0;font-size:26px}button,input,select{font:inherit;padding:8px 12px;margin:3px;border:1px solid #a9bbc7;border-radius:6px;background:white;color:inherit}button{cursor:pointer}table{background:white;width:100%;border-collapse:collapse;font-size:14px}td,th{padding:10px;text-align:left;vertical-align:top;border-bottom:1px solid #dae3ea}td{min-width:125px;overflow-wrap:anywhere}th{position:sticky;top:0}th,button.active{background:#16344b;color:white}small{display:block;color:#516c80;margin-top:5px}main{max-height:67vh;overflow:auto}</style>
<header><h1>Счета 1С · повторов 60 → 0</h1><p>270 фотографий · 1 190 строк · склад buh_kz_01 от 11.11.2026 · автоподбор без дробления и ручного выбора. Повтор — каждое следующее использование позиции внутри одного счёта.</p>
<b>985 → 987 заполненных строк · 10 новых · 54 замены · 8 потерь</b>
<p>Из 144 прежних пропусков появились 8 кандидатов. Из 90 спорных строк в 76 сохранился прежний выбор, 11 изменились, 3 опустели. Это оценки исходных строк. Все замены требуют проверки. Остаток указан до распределения. Проверка не означает физическую взаимозаменяемость.</p></header>
<nav><div id="tabs"></div><input id="q" placeholder="Товар или ID"><select id="p"><option value="">Все проекты</option><option>17</option><option>18</option><option>19</option><option>21</option></select><span id="count"></span></nav>
<main><table><thead><tr><th>Проект и строка</th><th>Торгсофт</th><th>Было</th><th>Стало</th><th>Проверка</th><th>Задание</th></tr></thead><tbody></tbody></table></main>
<script>const rows=DATA,modes={'Новые':r=>r[1]=='Новое','Потери':r=>r[1]=='Потеря','Замены':r=>r[1]=='Замена','144 пропуска':r=>r[0]=='144 пропуска','90 спорных':r=>r[0]=='90 спорных','Остались пустыми':r=>!r[6],'Все':r=>true};
let active='Новые';const get=s=>document.querySelector(s),q=get('#q'),p=get('#p');
function add(el,tag,text){let n=document.createElement(tag);n.textContent=text;el.append(n);return n}
for(let m in modes)add(get('#tabs'),'button',m).onclick=()=>{active=m;draw()}
function draw(){let n=0,b=get('tbody');b.replaceChildren();for(const t of document.querySelectorAll('button'))t.className=t.textContent==active?'active':'';
for(let r of rows){if(!modes[active](r)||(p.value&&p.value!=r[2])||!r.join(' ').toLowerCase().includes(q.value.toLowerCase()))continue;
let tr=add(b,'tr','');n++;add(add(tr,'td',r[2]+' · №'+r[11]),'small',r[1]);add(add(tr,'td',r[3]),'small','Нужно '+r[4]);add(tr,'td',r[5]||'—');let now=add(tr,'td',r[6]||'—');if(r[6])add(now,'small','Остаток '+r[7]+' '+r[8]);add(tr,'td',r[9]);add(tr,'td',r[10])}get('#count').textContent=n+' строк'}
q.oninput=p.onchange=draw;draw()</script></html>"""
    (REPORT/"unique.html").write_text(template.replace("DATA",json.dumps(rows,ensure_ascii=False).replace("<","\\u003c")),encoding="utf8")


if __name__=="__main__":
    main()
