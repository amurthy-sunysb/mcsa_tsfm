# LIAS seed experiments

Linear SVM and logistic regression (unscaled and scaled) on the saved LIAS features, repeated for every split seed in `SEEDS` ([common/seed_experiments.py](../common/seed_experiments.py)).

1. Put the feature files in `data/features/LIAS/` (e.g. `moment_w1024.csv`).
2. Run any of `lias_seeds_TSFRESH.ipynb`, `lias_seeds_MOMENT.ipynb`, `lias_seeds_MANTIS.ipynb` from this folder.

| File | Purpose |
|---|---|
| `lias_seeds_*.ipynb` | One notebook per feature type |
| `results/<feature_type>.csv` | One row per run, seed, model and scaling; a rerun only does the missing rows (not committed) |
