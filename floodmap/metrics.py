import numpy as np

def binary_metrics(pred, truth, valid=None):
    p, y = np.asarray(pred).astype(bool), np.asarray(truth).astype(bool)
    m = np.ones(y.shape, bool) if valid is None else valid
    tp = np.sum(p & y & m); fp = np.sum(p & ~y & m); fn = np.sum(~p & y & m)
    return {"iou": tp / max(tp + fp + fn, 1), "f1": 2*tp / max(2*tp + fp + fn, 1), "precision": tp / max(tp + fp, 1), "recall": tp / max(tp + fn, 1), "valid_pixels": int(m.sum())}
