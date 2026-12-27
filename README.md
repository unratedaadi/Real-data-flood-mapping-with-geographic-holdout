# Real-data flood mapping with geographic holdout

Reproducible offline benchmark for testing whether flood segmentation generalizes to events absent from training. The default task is Sen1Floods11 Sentinel-1 SAR → flood mask.

This is a benchmark, not a validated warning system.

## Measured event-holdout result

After replacing non-finite SAR values and applying pixel-wise valid-mask loss, the five-epoch model selected a 0.20 threshold on validation data (mean validation F1 0.375). On held-out test events, mean chip IoU / F1 were 0.340 / 0.426 for Paraguay and 0.334 / 0.435 for Sri Lanka. These are offline, event-level results; the model has not been validated for operational flood warning. The exact outputs are in `reports/fixed/`.

## Dataset download

This project uses the official Sen1Floods11 v1.1 dataset from Cloud to Street. The dataset is not committed to this repository because it contains several gigabytes of GeoTIFF imagery and labels.

Read the full instructions in [`DATA.md`](DATA.md). With Google Cloud Storage tools installed, download it with:

```bash
mkdir -p data/sen1floods11
gsutil -m rsync -r gs://sen1floods11/v1.1 data/sen1floods11
```

The benchmark needs the hand-labeled Sentinel-1 and label layers under:

```text
data/sen1floods11/v1.1/data/flood_events/HandLabeled/S1Hand/
data/sen1floods11/v1.1/data/flood_events/HandLabeled/LabelHand/
```

Dataset documentation and citation information are provided in [`docs/data.md`](docs/data.md).

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e '.[dev]'

# Download the dataset separately (about 14 GB):
gsutil -m rsync -r gs://sen1floods11 data/sen1floods11

python -m floodmap.cli make-split --data-root data/sen1floods11 --out splits/event_holdout.json
python -m floodmap.cli preprocess --data-root data/sen1floods11 --split splits/event_holdout.json --out artifacts/preprocessed
python -m floodmap.cli train --data-root data/sen1floods11 --split splits/event_holdout.json --out artifacts/run
python -m floodmap.cli evaluate --data-root data/sen1floods11 --split splits/event_holdout.json --run artifacts/run --out reports
```

Use `--help` on each command. The code also accepts a local folder containing `EVENT_CHIPID_S1.tif` and `EVENT_CHIPID_QC.tif` files, so a sample checkout can be used for a smoke test.

## Dataset contract

Sen1Floods11 v1.1 documents S1 as two Float32 dB bands (VV, VH), QC as Int16 values `-1`/`0`/`1`, and 512×512 georeferenced GeoTIFF chips in EPSG:4326 at 10 m. S2 is optional and is not silently mixed into the SAR experiment. See [`docs/data.md`](docs/data.md).

## Outputs

* `splits/event_holdout.json`: exact event lists and chip IDs.
* `artifacts/run/`: baseline threshold, trained model, configs, and georeferenced predictions.
* `reports/per_event_metrics.csv` and `reports/metrics_summary.json`: IoU, F1, precision, recall per event plus distribution summaries.
* `reports/maps/`: RGB false-positive / missed-flood GeoTIFFs and PNG previews.

## Limitations

Event names and metadata are dataset-provided; geography holdout is therefore an event-level proxy for spatial/temporal transfer, not a causal estimate of deployment performance. Thresholds are selected on validation events only. Results depend on nodata handling, label quality, event composition, and the chosen split seed. The model is intentionally small and is not calibrated for real-time use.

## Citation

Bonafilia et al. (2020), *Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1*, CVPR Workshops.
