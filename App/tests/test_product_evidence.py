from App.ocr import real40
from App.ocr.product_evidence import build_fragments, fragment_match
from App.ocr.receipt_lexicon import Lexicon


def test_fragments_need_independent_anchors_and_consistent_numbers():
    name = 'Арматура для бачка унитаза нижняя 1/2 NA 202 AQUAPLAST'
    lex = Lexicon([name])
    lex.fragments = build_fragments(lex.keys)
    raw = name.replace('унитаза', 'унитаэа')
    assert fragment_match(raw,lex) == name
    assert fragment_match(raw.replace('202','203'),lex) is None
    assert fragment_match(raw.replace('1/2','12'),lex) is None
    assert fragment_match('NA 202 AQUAPLAST',lex) is None
    lex = Lexicon([name,name.replace('нижняя','верхняя')])
    lex.fragments = build_fragments(lex.keys)
    assert fragment_match(raw,lex) is None


def test_catalog_ignores_dynamic_prices(tmp_path):
    import openpyxl
    from App.ocr.ocr_catalog_eval import load_catalog
    book = openpyxl.Workbook()
    book.active.append(['Товар','Артикул','Закупочная цена','Розничная    цена'])
    book.active.append(['Кран шаровой 25','A',100,'1 234,50'])
    other = book.create_sheet()
    other.append(['Товар','Артикул','Закупочная цена','Цена'])
    other.append(['Кран шаровой 20','B',150,250])
    book.save(tmp_path/'test.xlsx')
    entries, _ = load_catalog(tmp_path)
    assert len(entries)==2
    for entry in entries:
        assert set(entry['sources'][0]) == {'workbook','sheet','row','article'}


def test_check_single_disputed_digit(monkeypatch):
    raw = 'Диск отрезной 160*1,8'
    correct = raw.replace('160','180')
    scan = real40.Check()
    scan.entries = [dict(char=c,line=0) for c in '16018']
    scan.entries[1].update(second='8',score=.99)
    scan.flags[0].append(scan.entries[1])
    cell = dict(real40_raw=raw,real40_retry=True)
    lex = Lexicon([correct])
    monkeypatch.setattr(real40,'disputed_digits',lambda *_: ([dict(votes=5,confidence=.99)],True))
    result = real40._digit_before_backup(cell,scan,lex)
    assert result['text']==correct and result['real40_raw']==raw and result['real40_review']
    assert real40._digit_before_backup(cell,scan,Lexicon([raw,correct])) is None
    monkeypatch.setattr(real40,'disputed_digits',lambda *_: ([dict(votes=4,confidence=.99)],True))
    assert real40._digit_before_backup(cell,scan,lex) is None
    monkeypatch.setattr(real40,'disputed_digits',lambda *_: ([dict(votes=5,confidence=.99)],True))
    scan.entries[1]['score']=.80
    assert real40._digit_before_backup(cell,scan,lex) is None


def test_fragment_route_does_not_override_digit_risk(monkeypatch):
    name = 'Арматура для бачка унитаза нижняя 1/2 NA 202 AQUAPLAST'
    raw = name.replace('унитаза','унитаэа')
    lex = Lexicon([name])
    lex.fragments = build_fragments(lex.keys)
    cell = dict(real40_raw=raw,text=raw,confidence=.84,real40_retry=True,real40_review=False)
    monkeypatch.setattr(real40,'_lexicon',lex)
    monkeypatch.setattr(real40,'read_name',lambda *_:cell.copy())
    monkeypatch.setattr(real40,'setting',lambda key,default:default)
    monkeypatch.setattr(real40,'fast_catalog_route',lambda *_:dict(text=raw,real40_review=True))
    result=real40.route(object(),1,(0,0),None)
    assert result['text']==name and result['real40_confirmation']=='fragments'
    cell['real40_review']=True
    assert real40.route(object(),1,(0,0),None)['text']==raw


def test_mine_errors_uses_image_indices(monkeypatch):
    from App.train.real40_worker import mine_errors
    monkeypatch.setattr(real40,'fast',lambda *_:['A1','A2','B1'])
    assert mine_errors(None,[(None,[1,2])]*3,['','A','1']) == {1:True,2:True}
