# Flood mapping benchmark report

## Scope
Offline Sen1Floods11 SAR benchmark with event/geography holdout. This is not a validated warning system.

## Results
- **Paraguay**: IoU 0.340, F1 0.426, precision 0.386, recall 0.656 (n=67)
- **Sri-Lanka**: IoU 0.334, F1 0.435, precision 0.417, recall 0.606 (n=42)

## Automated error analysis
Permanent-water and urban reference masks were not downloaded with S1/LabelHand, so those categories are not identifiable from this run. Error maps are provided for manual inspection; nodata pixels are excluded.

## Limitations
The split uses country/event-name groups as a geographic holdout proxy. Labels may contain ambiguity, and the small model is intentionally minimal. Results are offline benchmark evidence only.
