import numpy as np
import rasterio
from rasterio.transform import from_origin
from floodmap.split import make_split
from floodmap.cli import preprocess, train, evaluate

def write_chip(root, event, chip, seed):
    rng = np.random.default_rng(seed)
    profile = {"driver":"GTiff", "height":16, "width":16, "count":2, "dtype":"float32", "crs":"EPSG:4326", "transform":from_origin(0,16,0.0001,0.0001)}
    s1 = rng.normal(-20, 2, (2,16,16)).astype("float32")
    qc = np.zeros((16,16), dtype="int16"); qc[4:10,4:10] = 1; qc[0,0] = -1
    with rasterio.open(root / f"{event}_{chip}_S1.tif", "w", **profile) as dst: dst.write(s1)
    with rasterio.open(root / f"{event}_{chip}_QC.tif", "w", **{**profile, "count":1, "dtype":"int16"}) as dst: dst.write(qc, 1)

def test_end_to_end_smoke(tmp_path):
    for i, event in enumerate(["A", "B", "C"]): write_chip(tmp_path, event, "001", i)
    split_path = tmp_path / "split.json"; make_split(str(tmp_path), str(split_path), seed=1)
    from argparse import Namespace
    out = tmp_path / "run"; preprocess(Namespace(data_root=str(tmp_path), split=str(split_path), out=str(tmp_path/"prep")))
    train(Namespace(data_root=str(tmp_path), split=str(split_path), out=str(out), epochs=1))
    evaluate(Namespace(data_root=str(tmp_path), split=str(split_path), out=str(tmp_path/"report"), run=str(out)))
    assert (tmp_path/"report"/"per_event_metrics.csv").exists()
    assert list((tmp_path/"report"/"maps").glob("*_errors.tif"))
