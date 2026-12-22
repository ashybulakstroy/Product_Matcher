from types import SimpleNamespace
from threading import Condition

import numpy as np

from App.grid.table_preview import render, schedule, snapshot


def source():
    x,y = np.meshgrid(np.arange(41,dtype="f"),np.arange(21,dtype="f"))
    image = np.zeros((30,41,3),np.uint8)
    image[21:26,20:] = 255
    contour = [[20,20],[40,20],[40,25],[20,25]]
    return image,x,y,[0,20,40],[0,10,20],contour


def test_grid_and_total_use_shared_edges():
    image,asset = render(source(),[dict(row_id=1,kind="product")],{"quantity":0,"price":1})
    assert image.shape[:2] == (26,41)
    assert asset["cells"][1]["box"] == [[20,10],[40,10],[40,20],[20,20]]
    assert asset["totalBox"] == [[20,20],[40,20],[40,25],[20,25]]
    assert image[24,25,0] == 255


def test_no_footer_and_no_ocr_boxes():
    image,asset = render((*source()[:-1],None),[dict(row_id=1,kind="tax")],{})
    assert image.shape[:2] == (21,41)
    assert asset["totalBox"] is None
    assert len(asset["cells"]) == 2


def test_preview_is_post_result_and_reusable(tmp_path):
    job=SimpleNamespace(status="processing",condition=Condition(),directory=tmp_path,
                        id="abc",table_source=source(),result={"rows":[],"geometry":{"columns":{}}})
    assert snapshot(job)["status"]=="pending"
    job.status="done"
    schedule(job)
    info=job.table_future.result(timeout=5)
    assert info["status"]=="done" and not info["restored"]
    assert not hasattr(job,"table_source")
    del job.table_future
    assert snapshot(job)==info
