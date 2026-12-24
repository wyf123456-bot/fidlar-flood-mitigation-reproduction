---
name: flood-report-reproduction
description: Reproduce a flood-level forecasting experiment from an open research dataset, compare a baseline and a threshold-aware loss, and report limitations accurately.
---

# Flood report reproduction workflow

## Purpose

Use this workflow for a small, auditable partial reproduction of a research paper on flood-level forecasting. Do not present a simplified predictor as a reproduction of a paper's full control system.

## Required inputs

- A public paper with verifiable venue, publication date, and source code.
- A documented public dataset URL and the permitted use conditions.
- A chronological time series, forecast horizon, target fields, and any domain threshold used in the paper.
- Python dependencies from `requirements.txt`.

## Procedure

1. Record the paper DOI, official publication page, source repository, and data URL.
2. Implement preprocessing independently. Keep the order of time observations, state how missing values are handled, and fit scaling parameters on the training period only.
3. Create time windows for the documented lookback and horizon. Split by time; discard windows that cross split boundaries so labels cannot leak between splits.
4. Train a simple, named baseline with fixed seeds and log the configuration.
5. Add one narrowly scoped, measurable change. For rare flood-threshold points, apply a label-dependent weight to training error; do not use test labels to choose model settings.
6. Evaluate both models on exactly the same holdout windows. Report continuous errors and threshold precision, recall, and F1, including the precision/recall trade-off.
7. Save machine-readable metrics and generate figures directly from those metrics. Check axis labels, units, plotted series, and files before using them in a report.
8. Run the focused unit tests and save the exact command, seed, split, and final metrics.
9. State what was not reproduced (for example graph modules, control manager, or physical simulator), describe the limitations of overlapping windows, and distinguish local results from paper-reported results.
10. Add an AI-use declaration that names the assistance provided and identifies which outputs were actually run and verified.

## Commands for this repository

```powershell
python -m unittest discover -s tests -v
python run_reproduction.py --epochs 12 --batch-size 256 --threshold-weight 10 --seed 42
```
