# Flood mapping benchmark report

## Scope
Offline Sen1Floods11 SAR benchmark with event/geography holdout. This is not a validated warning system.

## Results
- **Paraguay**: IoU 0.000, F1 0.000, precision 0.000, recall 0.000 (n=67)
- **Sri-Lanka**: IoU 0.000, F1 0.000, precision 0.000, recall 0.000 (n=42)

## Automated error analysis
Permanent-water and urban reference masks were not downloaded with S1/LabelHand, so those categories are not identifiable from this run. Error maps are provided for manual inspection; nodata pixels are excluded.

## Limitations
The split uses country/event-name groups as a geographic holdout proxy. Labels may contain ambiguity, and the small model is intentionally minimal. Results are offline benchmark evidence only.
