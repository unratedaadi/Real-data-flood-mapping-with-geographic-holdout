# Dataset download guide

## Source

The benchmark uses Sen1Floods11 v1.1, published by Cloud to Street. The official repository and documentation are available at:

<https://github.com/cloudtostreet/Sen1Floods11>

The public Google Cloud Storage bucket is:

```text
gs://sen1floods11
```

## Download

Install the Google Cloud Storage command-line tool, then run:

```bash
mkdir -p data/sen1floods11
gsutil -m rsync -r gs://sen1floods11/v1.1 data/sen1floods11
```

The full v1.1 tree includes data, metadata, splits, checkpoints, and a STAC catalog. For this benchmark, the required layers are:

```text
data/sen1floods11/v1.1/data/flood_events/HandLabeled/S1Hand/
data/sen1floods11/v1.1/data/flood_events/HandLabeled/LabelHand/
```

The code also needs the metadata file at:

```text
data/sen1floods11/v1.1/Sen1Floods11_Metadata.geojson
```

You can pass the hand-labeled directory directly to the CLI:

```bash
python -m floodmap.cli make-split \
  --data-root data/sen1floods11/v1.1/data/flood_events/HandLabeled \
  --out splits/event_holdout.json
```

## Why the data is not in GitHub

Sen1Floods11 contains large GeoTIFF files and is too large for a normal GitHub repository. Keeping it external makes the code repository smaller and lets users obtain the data from its official source.

## Citation

Bonafilia, D., Tellman, B., Anderson, T., and Issenberg, E. (2020). *Sen1Floods11: a georeferenced dataset to train and test deep learning flood algorithms for Sentinel-1*. CVPR Workshops, 210–211.
