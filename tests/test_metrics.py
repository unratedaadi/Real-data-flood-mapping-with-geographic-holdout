import numpy as np
from floodmap.metrics import binary_metrics

def test_metrics_ignore_nodata():
    out=binary_metrics(np.array([[1,0,1]]), np.array([[1,1,0]]), np.array([[1,0,1]]))
    assert out["iou"] == 0.5 and out["precision"] == 0.5 and out["recall"] == 1.0
