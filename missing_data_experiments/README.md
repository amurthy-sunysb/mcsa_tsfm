# Missing-data experiments

Leave one broken-bar class, or one operating setting (IEEE load, LIAS speed), out of training but keep it in the test set ([common/missing_data_experiments.py](../common/missing_data_experiments.py)). Uses the saved features in `data/features/`, one split (`SPLIT_SEED` = 67) and the models of the seed experiments (linear SVM, logistic regression).

Run any notebook from this folder. Set `RUNS`, `HOLDOUTS` and `SCALINGS` in its config cell.

| File | Purpose |
|---|---|
| `ieee_missing_*.ipynb`, `lias_missing_*.ipynb` | One notebook per dataset and feature type, so they can run in parallel |
| `results/<dataset>_<feature_type>.csv` | One row per run, holdout, model and scaling; a rerun only does the missing rows (not committed) |
