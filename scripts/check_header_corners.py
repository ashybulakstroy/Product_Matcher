"""Regression check for top corners that previously touched the ROI boundary."""
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'App/grid'))
from fastest_grid import FastestGrid
from App.train.collector import bounds


def main():
    detector = FastestGrid()
    for job_id, side in (
        ('4e632f2bf0f74392871323a9019c8943', 'left'),
        ('345eec8887194e1b8fad94add6c29ca4', 'right'),
        ('462af64ddfce461bb29c4b23066dd4d5', 'right'),
    ):
        job = ROOT / 'data/output' / job_id
        image = cv2.imdecode(np.fromfile(job/'original.png', np.uint8), 1)
        with np.load(job/'grid_mesh.npz') as mesh:
            shape = mesh['cells'].shape
        result, route = detector.solve(image)
        assert result and result['state']=='candidate_supported', (job_id, route)
        cells = np.array(result['cells']).reshape(shape)
        assert cells[0,:,:,1].min() > result['roi'][1]+4
        assert result['total_row']['state']=='boxed_candidate'
        amount = np.array(result['total_row']['amount'])
        assert bounds(dict(cells=cells, amount=amount), image, len(cells)-1), job_id
        edge = cells[0,0 if side=='left' else -1,:9]
        x = np.arange(int(edge[0,0])+5,int(edge[-1,0])-4)
        y = np.interp(x, edge[:,0], edge[:,1])
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        offsets = np.arange(-5,6)[:,None]
        delta = offsets[gray[np.rint(y).astype(int)+offsets,x].argmin(0),0]
        error = abs(np.rint(y)+delta-y)
        print(job_id[:6], side, 'median pixel error', round(np.median(error),2),
              'p90', round(np.percentile(error,90),2))
        assert np.median(error)<.75 and np.percentile(error,90)<1.25
        if side=='left':
            assert abs(edge[0,1]-408)<1
            assert abs(edge[-1,1]-416)<1


if __name__ == '__main__':
    main()
