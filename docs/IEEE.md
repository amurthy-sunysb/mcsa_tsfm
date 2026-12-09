# IEEE broken rotor bar dataset

Source: [IEEE DataPort](https://ieee-dataport.org/open-access/experimental-database-detecting-and-diagnosing-rotor-broken-bar-three-phase-induction) (DOI [10.21227/fmnm-bn95](https://doi.org/10.21227/fmnm-bn95)).

## How to run

1. Download the zip (free IEEE login) and put the `struct_*.mat` files in `data/`.
2. Convert to CSV, at the original 50 kHz:

   ```bash
   uv run python IEEE/convert_IEEE_mat.py data/struct_*.mat --start 150000
   ```

   This gives all 400 recordings as CSVs (about 11 GB). One of them, `rs_torque05_09`, was recorded with the motor off; it is kept (see [IEEE/README.md](../IEEE/README.md#problems-in-the-recordings)).

   The window size is set for 50 kHz: the three IEEE demo notebooks (TSFresh, Mantis, MOMENT) use windows of 35 × 1024 = 35,840 samples, which cover 0.72 s, the same length of time as a 1024-sample LIAS window. For TSFresh and MOMENT each window is averaged down to 512 values (70 samples per value), as LIAS windows are averaged from 1024 to 512; MOMENT cannot take more than 512 values. Mantis gets the full 35,840 samples (`process_single_file(..., downsample=False)`), one recording at a time to keep the memory use low. `process_single_file()` accepts any window size that is a multiple of 512.

   Add `--n-samples 100000` for a quick test set (2 s per recording, 4 windows of 35,840 samples; code check only).
3. Optional: run `notebooks/IEEE_data_preparation.ipynb` to look at the windows.
4. Run the demo notebooks: `notebooks/ieee_demo_TSFRESH.ipynb`, `ieee_demo_MANTIS.ipynb` and `ieee_demo_MOMENT.ipynb`. They follow the same steps as the LIAS demo notebooks: windows, features per phase, `rename_and_merge()`, `add_labels_IEEE()`, a split by recording stratified on condition and load, scaling, and six models with a summary table.

Don't commit `data/`.

## Files

| File | Purpose |
|---|---|
| `IEEE/convert_IEEE_mat.py` | `.mat` → CSV + `labels.csv` |
| `IEEE/IEEE_constants.py` | Paths and column numbers |
| `IEEE/prepare_IEEE.py` | Loads CSVs and windows them; `add_labels_IEEE()` adds `class` and `file_group` after merging |
| `common/windowing.py` | Windowing and downsampling (shared with LIAS) |
| `common/tsfresh_features.py` | TSFresh features (shared with LIAS) |
| `common/moment_embeddings.py`, `common/mantis_embeddings.py` | MOMENT and Mantis embeddings (shared with LIAS) |
| `common/feature_merging.py`, `common/classification.py` | Merging the phases, the split, scaling, models (shared with LIAS) |
| `common/device.py` | Picks the GPU or CPU. Mantis runs on the CPU on a Mac, because it gives different features on the Apple GPU |
| `notebooks/IEEE_data_preparation.ipynb` | Builds windows and DataFrames |
| `notebooks/ieee_demo_TSFRESH.ipynb`, `ieee_demo_MANTIS.ipynb`, `ieee_demo_MOMENT.ipynb` | TSFresh, Mantis and MOMENT experiments on IEEE |
