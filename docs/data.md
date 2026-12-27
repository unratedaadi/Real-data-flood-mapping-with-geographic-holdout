# Sen1Floods11 data notes

The repository documentation says the v1.1 bucket is `gs://sen1floods11` and files follow `EVENT_CHIPID_LAYER.tif`. Each layer is a separate GeoTIFF; chips are 512×512, WGS 84 / EPSG:4326, approximately 10 m.

| Layer | Type | Meaning | Loader behavior |
|---|---|---|---|
| `S1` | Float32, 2 bands | VV and VH in dB | Keep values as floats; normalize per band using training statistics. |
| `QC` | Int16, 1 band | `-1` invalid, `0` not water, `1` water | Mask `-1`; never treat it as background. |
| `S2` | UInt16, 13 bands | TOA reflectance ×10000 | Optional and excluded by default; if used, document cloud/missing handling. |

The event metadata GeoJSON includes event ID, dates, country, orbit, and chip counts. This project groups by the filename event prefix and verifies metadata when available. No random tile split is used.
