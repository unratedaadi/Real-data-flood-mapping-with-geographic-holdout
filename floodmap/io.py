from pathlib import Path
import numpy as np
import rasterio

def discover(root: str | Path) -> list[dict]:
    root = Path(root)
    records = {}
    # v1.1 stores layers in separate HandLabeled folders and names them
    # EVENT_CHIPID_S1Hand.tif / EVENT_CHIPID_LabelHand.tif.
    s1_paths = list(root.rglob("*_S1Hand.tif")) + list(root.rglob("*_S1.tif"))
    for path in s1_paths:
        if path.name.startswith("._"): continue
        suffix = "_S1Hand.tif" if path.name.endswith("_S1Hand.tif") else "_S1.tif"
        stem = path.name[:-len(suffix)]
        label = path.with_name(stem + "_LabelHand.tif")
        qc = path.with_name(stem + "_QC.tif")
        if not label.exists():
            label = next((p for p in root.rglob(stem + "_LabelHand.tif") if not p.name.startswith("._")), label)
        if not label.exists() and qc.exists(): label = qc
        if label.exists():
            event = stem.rsplit("_", 1)[0]
            records[stem] = {"chip_id": stem, "event": event, "s1": str(path), "qc": str(label)}
    return sorted(records.values(), key=lambda x: x["chip_id"])

def read_pair(record: dict):
    with rasterio.open(record["s1"]) as src:
        x = src.read().astype("float32")
        profile = src.profile.copy()
    with rasterio.open(record["qc"]) as src:
        y = src.read(1).astype("int16")
    if x.shape[0] != 2 or y.shape != x.shape[1:]:
        raise ValueError(f"Unexpected shapes for {record['chip_id']}: S1={x.shape}, QC={y.shape}")
    valid = np.isfinite(x).all(axis=0) & (y >= 0)
    return x, y, valid, profile
