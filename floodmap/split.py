import json
from pathlib import Path
import numpy as np
from .io import discover

def make_split(root: str, out: str, seed: int = 11, test_fraction: float = .2, val_fraction: float = .2):
    records = discover(root)
    events = sorted({r["event"] for r in records})
    if len(events) < 3: raise ValueError("Need at least 3 events for train/validation/test holdout")
    rng = np.random.default_rng(seed); rng.shuffle(events)
    n_test = max(1, round(len(events) * test_fraction)); n_val = max(1, round(len(events) * val_fraction))
    if n_test + n_val >= len(events): n_test, n_val = 1, 1
    groups = {"test": sorted(events[:n_test]), "validation": sorted(events[n_test:n_test+n_val]), "train": sorted(events[n_test+n_val:])}
    payload = {"seed": seed, "unit": "event", "events": groups, "chips": {k: [r["chip_id"] for r in records if r["event"] in v] for k,v in groups.items()}}
    Path(out).parent.mkdir(parents=True, exist_ok=True); Path(out).write_text(json.dumps(payload, indent=2) + "\n")
    return payload

def load_split(path: str): return json.loads(Path(path).read_text())
