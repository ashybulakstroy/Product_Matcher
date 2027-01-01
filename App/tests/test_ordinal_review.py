from App.geometry.ordinal_grid_recovery import reread_ordinals, save_ordinal_debug
import numpy as np


def test_mismatch_keeps_observations_for_review(tmp_path):
    observations={1:dict(text='2',confidence=.99,value=2)}
    report=reread_ordinals(observations,{},None)
    assert report['status']=='mismatch'
    save_ordinal_debug(tmp_path,report,{1:np.zeros((20,20),np.uint8)})
    assert (tmp_path/'problem_grid_numbers'/'initial_001.png').exists()
