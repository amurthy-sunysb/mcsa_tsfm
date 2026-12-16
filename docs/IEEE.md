# IEEE broken rotor bar dataset

Source: [IEEE DataPort](https://ieee-dataport.org/open-access/experimental-database-detecting-and-diagnosing-rotor-broken-bar-three-phase-induction) (DOI [10.21227/fmnm-bn95](https://doi.org/10.21227/fmnm-bn95)).

## How to run

1. Download the zip (free IEEE login) and put the `struct_*.mat` files in `data/`.
2. Convert to CSV, at the original 50 kHz:

   ```bash
   uv run python IEEE/convert_IEEE_mat.py data/struct_*.mat --start 150000
   ```

   This gives all 400 recordings as CSVs (about 11 GB). One of them, `rs_torque05_09`, was recorded with the motor off; it is kept (see [IEEE/README.md](../IEEE/README.md#problems-in-the-recordings)).

   The window sizes are set for 50 kHz. An IEEE window cannot match the LIAS windows (512, 1024 and 2048 samples at 1,428.57 Hz) both in length of time and in number of samples, so the three IEEE demo notebooks (TSFresh, Mantis, MOMENT) run two versions, each with three window sizes and 50% overlap (see `IEEE/IEEE_constants.py`):

   - **Duration-matched:** 17,920, 35,840 and 71,680 samples (35 × 512, 35 × 1024 and 35 × 2048), which cover 0.36, 0.72 and 1.43 s like the LIAS windows: 92, 45 and 22 windows per recording. MOMENT gets each window averaged down to 512 values, because it cannot take more than 512. TSFresh and Mantis get all the samples (`process_single_file(..., downsample=False)`), one recording at a time to keep the memory use low.
   - **Size-matched:** 512, 1024 and 2048 samples like the LIAS windows (10, 20 and 41 ms), averaged down to 512 values as on LIAS. A recording has 3,284, 1,641 and 820 of them, too many to embed and train on, so only the first 92 are kept for every size (`SIZE_MATCHED_MAX_WINDOWS`), as many as the 17,920-sample windows give. So the three size-matched runs train on the same number of windows, and cover the first 0.48, 0.95 and 1.9 s of each recording.

   `process_single_file()` accepts any window size that is a multiple of 512.

   Add `--n-samples 100000` for a quick test set (2 s per recording; code check only). The demo notebooks check that every recording has 92, 45 or 22 windows, which only holds for the full recordings, so on the quick test set they stop at that check. They save the features before that check, so delete `data/features/IEEE_duration_matched/` and `data/features/IEEE_size_matched/` before the full run (or set `RECOMPUTE = True`). Otherwise the full run loads the quick-test features and stops at the same check.
3. Optional: run `notebooks/IEEE_data_preparation.ipynb` to look at the windows.
4. Run the demo notebooks: `notebooks/ieee_demo_TSFRESH.ipynb`, `ieee_demo_MANTIS.ipynb` and `ieee_demo_MOMENT.ipynb`. They follow the same steps as the LIAS demo notebooks: windows, features per phase, `rename_and_merge()`, `add_labels_IEEE()`, a split by recording stratified on condition and load, scaling, and six models, with one summary table for all six runs.

   The merged features of each run are saved to `data/features/IEEE_duration_matched/` and `data/features/IEEE_size_matched/` (e.g. `mantis_w35840.csv`, about 8.3 GB for all 18 runs) and loaded from there the next time, so they are only made once. Set `RECOMPUTE = True` in a notebook's settings to make them again (see [Saved features](../README.md#saved-features)).

   The first run takes long. On an Apple M4 (16 GB), with the three notebooks running at the same time, it takes about:

   | Notebook | Making the features | Training and testing the models |
   |---|---|---|
   | TSFresh | 6.6 h | 6.0 h |
   | MOMENT | 7.5 h | 4.4 h |
   | Mantis | 2.6 h | 1.5 h |

   The full-resolution TSFresh and Mantis runs and the MOMENT runs with 92 windows per recording (17,920 samples and the three size-matched runs) take the longest to make, and the runs with 92 windows per recording take the longest to train. Loading the saved features instead takes seconds, so after the first run only the models take time. The linear SVM on unscaled TSFresh features is skipped for the duration-matched runs, because at full resolution it does not finish (see the notebook).

Don't commit `data/`.

## Files

| File | Purpose |
|---|---|
| `IEEE/convert_IEEE_mat.py` | `.mat` → CSV + `labels.csv` |
| `IEEE/IEEE_constants.py` | Paths, column numbers, sample rate, where the windows start, and the window sizes |
| `IEEE/prepare_IEEE.py` | Loads CSVs and windows them; `add_labels_IEEE()` adds `class` and `file_group` after merging |
| `common/windowing.py` | Windowing and downsampling (shared with LIAS) |
| `common/tsfresh_features.py` | TSFresh features (shared with LIAS) |
| `common/moment_embeddings.py`, `common/mantis_embeddings.py` | MOMENT and Mantis embeddings (shared with LIAS) |
| `common/feature_merging.py`, `common/classification.py` | Merging the phases, the split, scaling, models (shared with LIAS) |
| `common/feature_files.py` | Saves the merged features of a run to `data/features/` and loads them back exactly (shared with LIAS) |
| `common/device.py` | Picks the GPU or CPU. Mantis runs on the CPU on a Mac, because it gives different features on the Apple GPU |
| `notebooks/IEEE_data_preparation.ipynb` | Builds windows and DataFrames |
| `notebooks/ieee_demo_TSFRESH.ipynb`, `ieee_demo_MANTIS.ipynb`, `ieee_demo_MOMENT.ipynb` | TSFresh, Mantis and MOMENT experiments on IEEE |
