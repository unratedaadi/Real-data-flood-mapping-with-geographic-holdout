import numpy as np
from floodmap.metrics import binary_metrics
from floodmap.cli import norm

def test_metrics_ignore_nodata():
    out=binary_metrics(np.array([[1,0,1]]), np.array([[1,1,0]]), np.array([[1,0,1]]))
    assert out["iou"] == 0.5 and out["precision"] == 0.5 and out["recall"] == 1.0

def test_normalization_replaces_nonfinite_sar_pixels():
    x = np.array([[[np.nan, -15.0]], [[np.inf, -20.0]]], dtype="float32")
    out = norm(x)
    assert np.isfinite(out).all()
    assert np.all(out == 0)
