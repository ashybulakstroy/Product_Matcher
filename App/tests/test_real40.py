from unittest.mock import Mock
import pytest
from App.ocr import real40
from App.ocr.receipt_editing import initialize_row
from App.train.real40_training import Training


def test_concurrent_inference_keeps_audit_local(monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    ready=Barrier(2)
    def fast(model,chars,lines,owners,context,audit,q):
        audit.flags[lines[0]].append(True)
        q[0]=.95
        ready.wait(timeout=3)
        return lines
    monkeypatch.setattr(real40,'sessions',lambda:(None,None,None))
    monkeypatch.setattr(real40,'fast',fast)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results=list(pool.map(real40.infer,[['A'],['B']]))
    assert results==[(['A'],[.95],{'A'}),(['B'],[.95],{'B'})]


@pytest.mark.parametrize("bits,expected", [
    ([], []), ([False], []), ([True], [(0, 1)]),
    ([True, False, True, True], [(0, 1), (2, 4)]),
    ([False, True, True, False], [(1, 3)]),
])
def test_ink_runs_at_crop_edges(bits, expected):
    import numpy as np
    from App.ocr.text_selective import _runs
    assert _runs(np.array(bits, dtype=bool)) == expected


def test_real40_gray_and_color_decode_identically():
    import cv2
    import numpy as np
    color = np.random.default_rng(13).integers(0, 256, (25, 80, 3), dtype=np.uint8)
    gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
    model = Mock()
    model.run.return_value = [np.eye(3, dtype=np.float32)[[1,1,0,1,2,2]].T[None,:,None,:]]
    for image in (color, gray):
        assert real40.fast(model, ' AB', [image], [0], False) == ['AAB']
    a, b = model.run.call_args_list
    np.testing.assert_array_equal(a.args[1]['line'], b.args[1]['line'])


def test_short_table_lane_defaults(monkeypatch):
    from App.ocr import cell_mode
    options = {}
    monkeypatch.setattr(cell_mode, 'setting', options.get)
    monkeypatch.setattr(cell_mode, 'positive_int', options.get)
    assert [cell_mode._name_lane_count(n) for n in range(1, 6)] == [1, 2, 2, 2, 4]
    options['OCR_REAL40_ENABLE'] = '0'
    assert cell_mode._name_lane_count(4) == 4
    options.update(OCR_REAL40_ENABLE='1', OCR_NAME_LANES=3)
    assert cell_mode._name_lane_count(4) == 3
    options['OCR_SPLIT_ROWS'] = '0'
    assert cell_mode._name_lane_count(4) == 1


def test_catalog_before_repeat_requires_unique_dimensions():
    from App.ocr.receipt_lexicon import Lexicon
    name = 'ГКЛ стена "Knauf" т.12,5мм (1,20х2,50=3м2)'
    raw = name.replace('"Knauf', 'Кпаu')
    cell = dict(real40_raw=raw, confidence=.91, text=raw)
    lex = Lexicon([name])
    assert not real40._catalog_before_repeat(dict(cell, real40_review=True), lex)
    assert not real40._catalog_before_repeat(dict(cell, confidence=.8), lex)
    other = name.replace('12,5', '12,6')
    assert not real40._catalog_before_repeat(cell, Lexicon([other]))
    assert not real40._catalog_before_repeat(cell, Lexicon([name, other]))
    assert real40._catalog_before_repeat(cell, lex)
    assert cell['text'] == name and cell['real40_raw'] == raw


def test_segments_reuse_ink(monkeypatch):
    import numpy as np
    from App.ocr import text_selective
    mask=np.zeros((44,100),np.uint8)
    mask[4:16,5:80]=mask[26:38,10:70]=255
    ink=Mock(return_value=mask)
    monkeypatch.setattr(text_selective,'ink',ink)
    assert text_selective.segments(mask)==([(0,21),(21,44)],'observed')
    ink.assert_called_once()


def test_primary_skips_backup(monkeypatch):
    primary = dict(text='Кран Ø15')
    monkeypatch.setattr(real40,'read_name',lambda *args:primary)
    backup=Mock()
    assert real40.route(None,1,(0,0),backup) is primary
    backup.assert_not_called()


def test_unavailable_primary(monkeypatch):
    monkeypatch.setattr(real40,'read_name',Mock(side_effect=FileNotFoundError()))
    assert real40.route(None,1,(0,0),lambda:dict(text='Кран'))['text']=='Кран'


def test_conflict_requires_review(monkeypatch):
    primary=dict(text='Кран Ø15',real40_raw='Кран Ø15',confidence=.8,real40_review=False,real40_retry=True)
    monkeypatch.setattr(real40,'read_name',lambda *args:primary)
    cell=real40.route(None,1,(0,0),lambda:dict(text='Кран Ø16',confidence=.99))
    assert cell['real40_review']
    row=initialize_row(dict(kind='product',cells=dict(name=cell),match=dict(best=dict(score=100,name='Кран Ø16'))))
    assert row['needs_name_review'] and row['name']=='Кран Ø15'


def test_duplicate_photo_cannot_be_own_control(tmp_path,monkeypatch):
    from App.train import real40_training as training
    monkeypatch.setattr(real40,'BASE',tmp_path)
    (tmp_path/'chars.json').write_text('["A"]')
    monkeypatch.setattr(training,'_samples',lambda folder:('photo',{'1.1':(None,b'blob')}))
    trainer=Training(tmp_path)
    body=dict(job='a'*32,photo='photo',role='train',labels={'1.1':'A'})
    trainer.save(body)
    trainer.save(dict(body,job='b'*32,role='control'))
    assert trainer.status()['counts']=={'control':dict(lines=1,photos=1)}
    with pytest.raises(ValueError):
        trainer.save(dict(body,labels={'1.1':'B'}))
    with pytest.raises(ValueError):
        trainer.apply()


def test_approval():
    from App.train.real40_worker import eligible
    before=dict(edits=4,exact=2,critical=[1],ms=3)
    after=dict(edits=1,exact=3,critical=[],ms=3)
    assert eligible(before,after)
    assert not eligible(before,dict(after,critical=[2]))
    assert not eligible(before,dict(after,ms=6))
    assert not eligible(after,after)


def test_targeted_digit_uses_reading_order(monkeypatch):
    import numpy as np
    audit=real40.Check()
    audit.entries=[dict(line=1,char='6'),dict(line=0,char='1')]
    audit.positions=[(np.ones((40,60),np.float32),24),(np.zeros((40,60),np.float32),24)]
    verifier=Mock()
    logits=np.zeros((5,11))
    logits[:,8]=12
    verifier.run.return_value=[logits]
    monkeypatch.setattr(real40,'sessions',lambda:(None,verifier,None))
    checks,ok=real40.disputed_digits(audit,'1,6','1,8')
    assert ok and checks[0]['value']=='8'
    assert verifier.run.call_args.args[1]['patch'].mean()==1
    assert not real40.disputed_digits(audit,'1,6','1,9')[1]


@pytest.mark.parametrize('supported',[False,True])
def test_catalog_digit_disagreement(monkeypatch,supported):
    from App.ocr.receipt_lexicon import Lexicon
    monkeypatch.setattr(real40,'_lexicon',Lexicon(['Диск 1,8','Диск 1,6']))
    def primary(image,row,offset,audit):
        audit.positions.extend([None,None])
        return dict(text='Диск 1,6',real40_raw='Диск 1,6',confidence=.8,
                    real40_review=True,real40_retry=True)
    monkeypatch.setattr(real40,'read_name',primary)
    monkeypatch.setattr(real40,'disputed_digits',lambda *args:([dict(position=1,backup='8')],supported))
    result=real40.route(None,1,(0,0),lambda:dict(text='Диск 1,8',confidence=.99))
    assert result['text']==('Диск 1,8' if supported else 'Диск 1,6')
    assert result['real40_review']
    if not supported:assert result['real40_suggestion']=='Диск 1,8'


def test_exact_catalog_beats_confidence(monkeypatch):
    from App.ocr.receipt_lexicon import Lexicon
    monkeypatch.setattr(real40,'_lexicon',Lexicon(['Клей универсальный']))
    cell=dict(text='Клей универеальный',real40_raw='Клей универеальный',
              real40_retry=True,real40_review=False,confidence=.85)
    monkeypatch.setattr(real40,'read_name',lambda *args:cell)
    result=real40.route(None,1,(0,0),lambda:dict(text='Клей универсальный',confidence=.8))
    assert result['text']=='Клей универсальный'


def test_false_digit_requires_alphabetic_word_and_unchanged_codes():
    assert real40.word_confusion('3AМОK 50 мм 3УБР','ЗАМОК 50 мм ЗУБР')
    assert real40.word_confusion('Газ0вый ключ 2','Газовый ключ 2')
    assert not real40.word_confusion('3АМОК 50 мм','ЗАМОК 60 мм')
    assert not real40.word_confusion('3АМОК А50','ЗАМОК В50')
    assert not real40.word_confusion('Артикул 3М','Артикул ЗМ')


@pytest.mark.parametrize('symbol',['0','О','O'])
def test_diameter_kept_only_for_confirmed_measurement(symbol):
    from App.ocr.receipt_lexicon import Lexicon
    lex=Lexicon(['Коронка сверло Ø40','Коронка сверло Ø45'])
    assert real40.diameter_reading('Коронка свврло Ø40',f'Коронка сверло {symbol}40',lex)=='Коронка сверло Ø40'
    assert not real40.diameter_reading('Коронка свврло Ø40',f'Коронка сверло {symbol}45',lex)
    assert not real40.diameter_reading('Коронка свврло 40',f'Коронка сверло {symbol}40',lex)


@pytest.mark.parametrize('other,expected',[
    ('Грунтовка 905 22 кг','Грунтовка 905 22 кг'),
    ('Грунтовка 906 22 кг','Грунтовка S05 22 кг'),
    ('Грунтовка 905 25 кг','Грунтовка S05 22 кг'),
])
def test_disputed_code_needs_additional_reading(monkeypatch,other,expected):
    from App.ocr.receipt_lexicon import Lexicon
    monkeypatch.setattr(real40,'_lexicon',Lexicon(['Грунтовка 905 22 кг']))
    raw='Грунтовка S05 22 кг'
    primary=dict(text=raw,real40_raw=raw,confidence=.88,real40_review=True,real40_retry=True)
    monkeypatch.setattr(real40,'read_name',lambda *args:primary)
    monkeypatch.setattr(real40,'second_view',lambda *args:(other,.93,False))
    cell=real40.route(object(),1,(0,0),lambda:dict(text='Грунтовка 905 22 кг',confidence=.98))
    assert cell['text']==expected and cell['real40_raw']==raw
    assert cell['text_review_required'] and cell['real40_review']


def test_weak_merged_lines_require_clear_recovery(monkeypatch):
    from App.ocr.receipt_lexicon import Lexicon
    name='Клейкая лента 60/250'
    lex=Lexicon([name])
    primary=dict(real40_raw='975',confidence=.54)
    backup=dict(text='лента')
    for q,risk,accepted in [(.98,False,True),(.8,False,False),(.98,True,False)]:
        retry=Mock(return_value=(name,q,risk))
        monkeypatch.setattr(real40,'second_view',retry)
        result=real40.confirm_reading(1,primary,backup,None,lex)
        retry.assert_called_once_with(1,'lighting')
        assert result==((name,'lighting',True) if accepted else None)


def test_near_number_only_triggers_review(monkeypatch):
    import numpy as np
    from App.ocr import text_selective
    from App.ocr.receipt_lexicon import Lexicon
    raw='Кабель нагревающийся 90 м'
    monkeypatch.setattr(real40,'_lexicon',Lexicon(['Кабель нагревающийся 100 м']))
    monkeypatch.setattr(text_selective,'segments',lambda image:([(0,20)],'single'))
    monkeypatch.setattr(real40,'infer',lambda *a:([raw],[.97],set()))
    image=np.zeros((20,200,3),np.uint8)
    cell=real40.route(image,1,(0,0),lambda:dict(text=raw,confidence=.95))
    assert cell['text']==raw and cell['real40_review']


@pytest.mark.parametrize('raw,alternate,expected', [
    ('П1атрон на рель (мата1)','ПIатрон на рель (Матал)','Патрон на дрель (металл)'),
    ('Патрон Само9ажимной 13 мм (Металл)','ПIатрон ОамоЗажимной 13 мм (металл)',
     'Патрон Самозажимной 13 мм (металл)'),
])
def test_stray_digits_in_words_reuse_second_view(monkeypatch,raw,alternate,expected):
    from App.ocr.receipt_lexicon import Lexicon
    view = Mock(return_value=(alternate,.86,False))
    monkeypatch.setattr(real40,'second_view',view)
    primary = dict(text=raw,real40_raw=raw,confidence=.83,real40_review=True)
    result = real40.fast_catalog_route(primary,Lexicon([expected]),object())
    assert result['text']==expected and not result['real40_review']
    assert result['real40_raw']==raw
    view.assert_called_once()


def test_embedded_digit_cannot_override_size_or_code():
    from App.ocr.receipt_lexicon import Lexicon
    name = 'Патрон Самозажимной 13 мм (металл)'
    lex = Lexicon([name])
    raw = name.replace('з','9')
    for changed in ('10 мм','А13 мм','13 см'):
        assert not real40._confirmed_word_digits(raw.replace('13 мм',changed),name,name,lex)
    assert not real40._confirmed_word_digits(raw,name.replace('13','10'),name,lex)


def test_fast_catalog_preserves_conflicting_length(monkeypatch):
    from App.ocr.receipt_lexicon import Lexicon
    raw='Кабель нагревающийся 90 м'
    lex=Lexicon(['Кабель нагревающийся 100 м'])
    primary=dict(text=raw,real40_raw=raw,confidence=.85,real40_review=True)
    monkeypatch.setattr(real40,'second_view',lambda *args:(raw,.97,False))
    assert real40.fast_catalog_route(primary,lex,object()) is None


def test_numeric_conflict_reuses_alternate_view(monkeypatch):
    from App.ocr.receipt_lexicon import Lexicon
    raw='Кабель нагревающийся 90 м'
    candidate='Кабель нагревающийся 100 м'
    primary=dict(text=raw,real40_raw=raw,confidence=.85,real40_review=True,real40_retry=True)
    monkeypatch.setenv('OCR_REAL40_FAST_CATALOG','1')
    monkeypatch.setattr(real40,'_lexicon',Lexicon([candidate]))
    monkeypatch.setattr(real40,'read_name',lambda *args:primary)
    view=Mock(return_value=(raw,.97,False))
    monkeypatch.setattr(real40,'second_view',view)
    cell=real40.route(object(),1,(0,0),lambda:dict(text=candidate,confidence=.99))
    assert cell['text']==raw and cell['real40_review']
    view.assert_called_once()


@pytest.mark.parametrize('raw,name', [
    ('Locie 16о m', 'Loctite 160 m'),
    ('Муфта ØЗ2', 'Муфта Ø32'),
    ('Труба 1б мм', 'Труба 16 мм'),
    ('Труба 1В мм', 'Труба 18 мм'),
    ('Газ0вый ключ 2', 'Газовый ключ 2'),
])
def test_fast_catalog_lookalikes(raw,name):
    from App.ocr.receipt_lexicon import Lexicon
    primary=dict(text=raw,real40_raw=raw,confidence=.86,real40_review=True)
    cell=real40.fast_catalog_route(primary,Lexicon([name]))
    assert cell['text']==name and cell['real40_raw']==raw
    assert not cell['real40_review'] and not cell['text_review_required']


def test_fast_catalog_ambiguous_number():
    from App.ocr.receipt_lexicon import Lexicon
    raw='Loctite 16о m'
    primary=dict(text=raw,real40_raw=raw,confidence=.86,real40_review=True)
    lex=Lexicon(['Loctite 160 m','Loctite 168 m'])
    assert real40.fast_catalog_route(primary,lex)['real40_review']
    assert not real40.numeric_confusion('Loctite 16о m','Loctite 180 m')
    assert not real40.numeric_confusion('Ключ A16о','Ключ A160')


def test_fast_catalog_skips_backup_and_keeps_review(monkeypatch):
    from App.ocr.receipt_lexicon import Lexicon
    monkeypatch.setenv('OCR_REAL40_FAST_CATALOG','1')
    monkeypatch.setattr(real40,'_lexicon',Lexicon(['Муфта Стальная Ø25']))
    raw='Муфта Сталная Ø25'
    primary=dict(text=raw,real40_raw=raw,confidence=.82,real40_review=True,real40_retry=True)
    monkeypatch.setattr(real40,'read_name',lambda *args:primary)
    backup=Mock()
    cell=real40.route(object(),1,(0,0),backup)
    backup.assert_not_called()
    assert cell['text']=='Муфта Стальная Ø25' and cell['text_review_required']
    assert cell['real40_raw']==raw and 'real40_retry' not in cell


@pytest.mark.parametrize('label,is_tax',[('НДС 16 %',True),('НДС',False),('Кран 16 %',False)])
def test_last_cell_skips_real40_only_for_printed_vat(monkeypatch,label,is_tax):
    from App.ocr import engine,text_selective
    import numpy as np
    image=np.zeros((30,180,3),np.uint8)
    mask=np.zeros(image.shape[:2],np.uint8)
    mask[4:20,3:78]=255
    monkeypatch.setattr(text_selective,'ink',lambda im:mask)
    monkeypatch.setenv('OCR_REAL40_ENABLE','1')
    monkeypatch.setenv('OCR_REAL40_FAST_CATALOG','1')
    probe=Mock(return_value=dict(text=label))
    monkeypatch.setattr(engine,'_legacy_cell',probe)
    route=Mock(side_effect=lambda image,row,offset,legacy:legacy())
    monkeypatch.setattr(real40,'route',route)
    token=engine._TEXT_LAST_ROW.set(3)
    try:
        assert engine.read_cell(image,3,'name',(0,0))['text']==label
    finally:
        engine._TEXT_LAST_ROW.reset(token)
    assert route.call_count==int(not is_tax)
    probe.assert_called_once()
