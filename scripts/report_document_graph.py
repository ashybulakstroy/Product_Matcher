"""Regenerate the standalone report for the reviewed four-project benchmark."""
import csv
import json
import re
from collections import Counter
from scripts.audit_document_graph import REPORT, read

# Review notes refer to the frozen comparison, not to future matches.
REVIEWS = [
    ("клей 1000 fix", "Ближе", "Совпали назначение, 310 мл и белый цвет. Серия другая."),
    ("индикатор отвертка", "Ближе", "Совпадает артикул THT291408 после исправления смешанных букв."),
    ("скручиватель", "Ближе", "Совпадают назначение, длина 210 мм и деревянная рукоятка."),
    ("полусгон", "Спорно", "1/2″ соответствует DN15. У ниппеля резьба с обеих сторон."),
    ("слив раздвижной", "Спорно", "Совпадает ОРИО. Сифон не подтверждает назначение для унитаза."),
    ("кислородный", "Спорно", "Ø9 вместо Ø6. Пригодность для кислорода не установлена."),
    ("свет. панель", "Спорно", "30 Вт вместо 24 Вт. Круглая форма и встраиваемый монтаж не подтверждены."),
    ("прожектор luxray", "Ближе", "Совпадают марка, 100 Вт, 9 000 лм и IP65."),
    ("диск по бетону", "Спорно", "Исправлен материал обработки, диаметр 180 вместо 230 мм."),
    ("lxpal", "Спорно", "Искажено название прожектора. Предложен светильник другой марки. Сверить мощность по фото."),
    ("dsm125a", "Спорно", "Совпадают тип и серия DSM. Модель DSM02-125B отличается от DSM125A."),
]
# These checks flag risk, not an assertion that the pair is incorrect.
RISKS = [
    ("канистра", "ведро", "Открытая ёмкость вместо канистры"),
    ("насос|hacoc", "скваж|3xrm", "Сверить назначение насоса"),
    ("кольцо|ltm", "футорк", "Футорка вместо кольца"),
    ("наконечник|клемник", "гильза", "Сверить конструкцию, сечение и фасовку"),
    ("масляный радиатор", "конвектор", "Другой тип обогревателя"),
    ("керосин|уайт", "растворитель", "Другой состав, проверить литраж"),
    ("полиэтилен", "стрейч", "Проверить тип плёнки и единицу учёта"),
    ("зимн|берцы", "полуботин", "Проверить размер и утепление"),
    ("краги", "перчатки", "Защита для сварки не подтверждена"),
    ("кабель кг", "ввг", "Другой тип кабеля"),
    ("сгон|короткая резьба", "муфта|ниппель", "Сверить резьбу, диаметр и материал"),
    ("картридж.*полиф", "уголь", "Разный наполнитель"),
    ("лопата снег", "штыков|совков", "Другой тип лопаты"),
    ("смеситель водонаг", "смеситель", "Нагрев не подтверждён"),
    ("пускатель", "контактор", "Проверить напряжение катушки и ток"),
    ("автомат.*болтов", "автомат", "Проверить номинал и исполнение"),
    ("мультиметр", "тестер", "Ограниченные функции измерения"),
    ("красный", "черный", "Другой цвет"),
    ("нагель-дюбель", "дюбель", "Проверить размер и число штук в пачке"),
    ("водонагреватель элек", "water heater", "Сверить объём бака"),
    ("кислот|паяльн", "флюс", "Сверить состав"),
]


def build():
    before, after, reasons = [read(REPORT / (key+".json")) for key in ("before","after","diagnosis")]
    result = []
    for x,y,(status,note) in zip(before,after,reasons,strict=True):
        assert all(x[k] == y[k] for k in ("job","photo","i","a","q","snapshot","date"))
        source = y["a"].casefold().replace("ё","е")
        target = y["name"].casefold().replace("ё","е")
        change = "Без изменений"
        if x["cid"] != y["cid"]:
            change = "Замена" if x["name"] else "Добавлено"
            if target:
                status,note = next(((s,n) for key,s,n in REVIEWS if key in source), ("Спорно","Проверить изменение"))
            else:
                change = "Потеря"
        elif target:
            status,note = next((("Риск",n) for s,t,n in RISKS if re.search(s,source) and re.search(t,target)),
                               ("Не оценено",""))
        result.append([y["project"],y["a"],y["q"],x["name"],y["name"],y["stock"] or "",y["unit"] or "",
                       change,status,note,y["job"],y["i"]," · ".join(map(str,y["reasons"])) if change!="Без изменений" else ""])
    return result


def main():
    rows=build()
    headers=["Проект","Торгсофт","Нужно","Было","Стало","Остаток","Ед.","Изменение","Оценка","Комментарий","Задание","Строка","Связь"]
    problems=[r for r in rows if not r[4] or r[8] in ("Риск","Спорно")]
    for name, data in (("comparison",rows),("open",problems)):
        with (REPORT/(name+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f,delimiter=";")
            w.writerow(headers)
            w.writerows(data)
    print(Counter(r[8] for r in rows),len(problems))
    template="""<!doctype html><html lang="ru"><meta charset=utf-8><title>Поиск аналогов · проверка 1С</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>
body{font:15px/1.45 system-ui;color:#18334a;margin:2.5%;background:#f5f7fa}h1{font-size:28px;margin:8px 0}h2{font-size:18px}main{max-width:1600px;margin:auto}
header,section{background:white;padding:18px 22px;border:1px solid #dce4eb;border-radius:12px;margin:14px 0}p{max-width:1120px;margin:8px 0}
button,select,input{padding:9px 12px;margin:3px;border:1px solid #c4d3df;border-radius:7px;background:white;color:inherit;font:inherit}
button{cursor:pointer}button.on,th{background:#163b56;color:white}table{width:100%;border-collapse:collapse;font-size:14px;background:white}
td,th{text-align:left;vertical-align:top;border-bottom:1px solid #dee6ef;padding:10px}th{position:sticky;top:0}td{min-width:120px;overflow-wrap:anywhere}td:first-child{min-width:70px}small{display:block;color:#516d80;font-size:12px;margin-top:6px}summary{cursor:pointer}aside{max-height:70vh;overflow:auto}#total{padding:10px;font-weight:bold}
</style><main><header>ПРОЕКТ 21 · ПРОВЕРКА ПОДБОРА 1С<h1>Документальные аналоги · 977 → 985 из 1 190</h1>
<p>270 разных фотографий проектов 17, 18, 19 и 21. Разные снимки одного чека могут повторяться. Склад buh_kz_01 от 11.11.2026. Подбор без дробления с суммарной проверкой количества в каждом черновике.</p>
<p>8 добавлений, 8 замен, 0 потерянных строк. Заполненность выросла с 82,1% до 82,8%. Качество оценено отдельно по 16 изменениям. Веса связей задают приоритет поиска, а не вероятность совпадения.</p>
<details><summary>Где остались проблемы</summary>
<p>205 строк без предложения. В 144 случаях ручной поиск аналогов также пуст, в 28 ни один ручной вариант не покрывает количество, в 7 есть только варианты для ручного просмотра. Ещё 16 строк требуют проверки данных, 10 относятся к услугам. Отсутствие выдачи может быть связано с OCR или неполным справочником.</p>
<p>«Спорно» — изменённая строка с открытым вопросом. «Риск» — ранее заполненная строка, отмеченная по признакам расхождения. Эта проверка выборочная. «Не оценено» не означает правильность. Остаток в основной колонке указан до распределения, свободное количество в комментарии — после него.</p></details></header>
<section><div id="tabs"></div><input id="search" placeholder="Название, ID, комментарий" size="29"><select id="project"><option value="">Все проекты</option><option>17</option><option>18</option><option>19</option><option>21</option></select><select id="category"><option value="">Все оценки</option></select><span id="total"></span></section>
<aside><table><thead><tr><th>Проект</th><th>Торгсофт</th><th>Было</th><th>Стало</th><th>Проверка</th><th>Задание</th></tr></thead><tbody></tbody></table></aside></main>
<script>const rows=DATA, $=s=>document.querySelector(s),tabs=$('#tabs'),cat=$('#category'),q=$('#search'),p=$('#project');
const modes={'Изменения':r=>r[7]!='Без изменений','Новые':r=>r[7]=='Добавлено','Замены':r=>r[7]=='Замена','Открытые вопросы':r=>!r[4]||['Риск','Спорно'].includes(r[8]),'Пустые':r=>!r[4],'Спорные заполненные':r=>['Риск','Спорно'].includes(r[8]),'Все':r=>true};
let active='Изменения';
for(const name in modes){let b=document.createElement('button');b.textContent=name;b.onclick=()=>{active=name;cat.value='';render()};tabs.append(b)}
function add(parent,tag,text){let el=document.createElement(tag);el.textContent=text;parent.append(el);return el}
for(const s of new Set(rows.map(r=>r[8])))add(cat,'option',s);
function render(){for(let b of tabs.children)b.className=b.textContent==active?'on':'';
let body=$('tbody');body.replaceChildren();let count=0;
for(let r of rows){if(!modes[active](r)||(cat.value&&cat.value!==r[8])||(p.value&&p.value!==r[0])||!r.join(' ').toLowerCase().includes(q.value.toLowerCase()))continue;
let tr=add(body,'tr','');count++;
add(add(tr,'td',r[0]),'small',r[7]);add(add(tr,'td',r[1]),'small','Нужно '+r[2]);add(tr,'td',r[3]||'—');
let now=add(tr,'td',r[4]||'—');if(r[4])add(now,'small','Остаток '+r[5]+' '+r[6]);let info=add(tr,'td',r[8]);add(info,'small',r[9]);if(r[12])add(info,'small',r[12]);add(add(tr,'td',r[10]),'small','Строка '+r[11])}
$('#total').textContent=count+' строк'}
p.onchange=cat.onchange=q.oninput=render;render()</script></html>"""
    (REPORT/"report.html").write_text(template.replace("DATA",json.dumps(rows,ensure_ascii=False).replace("<","\\u003c")),encoding="utf8")


if __name__ == "__main__":
    main()

