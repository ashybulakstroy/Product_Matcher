import json
import cv2
import numpy as np
from App.train.memory import crop


def preview_png(directory, row, field):
    columns=json.loads((directory/'receipt.json').read_bytes())['geometry']['columns']
    with np.load(directory/'grid_mesh.npz') as mesh:
        if not 0 < row < len(mesh['cells']):
            raise ValueError('Invalid row')
        points=mesh['cells'][row,columns[field]]
    patch=crop(cv2.imread(str(directory/'original.png')),points)
    return cv2.imencode('.png',patch)[1].tobytes()
