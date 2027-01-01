from App.geometry.ordinal_grid_recovery import reread_ordinals, save_ordinal_debug
import numpy as np


def test_retry_preserves_confirmed_text_and_initial_trace():
    original = {i:dict(text=str(i),confidence=.99) for i in range(1,32)}
    original[16] = dict(text='186',confidence=.76)
    original[15]['confidence'] = .70
    calls = []
    def read(image,row):
        calls.append(row)
        return dict(text=str(row),confidence=.99)
    result = reread_ordinals(original,dict.fromkeys(original,object()),read)
    assert calls == [15,16]
    assert original[16]['text']=='186'
    assert result['status']=='consistent'
    assert result['reread_scope']=='local'


def test_repeated_shift_still_checks_whole_sequence():
    observed = {i:dict(text=str(i+(i>=3)),confidence=.99) for i in range(1,6)}
    result = reread_ordinals(observed,dict.fromkeys(observed,object()),
                             lambda image,row:dict(text=str(row),confidence=.99))
    assert result['reread_scope']=='full'
    assert len(result['reread_attempts'])==5


def test_mismatch_keeps_observations_for_review(tmp_path):
    observations={1:dict(text='2',confidence=.99,value=2)}
    report=reread_ordinals(observations,{},None)
    assert report['status']=='mismatch'
    save_ordinal_debug(tmp_path,report,{1:np.zeros((20,20),np.uint8)})
    assert (tmp_path/'problem_grid_numbers'/'initial_001.png').exists()
