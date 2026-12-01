# IEEE train/test split strategies

Notes for [notebooks/split_strategies_check.ipynb](../notebooks/split_strategies_check.ipynb). Checked 2026-11-30.

**Answer:** the split the demo notebooks use now (stratified by recording) has no contamination, and every broken-bar × torque combination has 8 training and 2 test recordings. That holds for all 20 seeds checked.

## What the split must do

The IEEE data has 400 recordings: 5 rotors (0 to 4 broken bars) × 8 torque settings (0.5 to 4.0 Nm) × 10 repetitions. Each recording is cut into 45 windows, and the models train on windows.

1. **No contamination:** all windows of a recording go to the same side. Windows of one recording overlap and look alike, so a recording in both sets makes the test too easy.
2. **Full coverage:** every broken-bar × torque combination (40 in all) has recordings in both the training and the test set.

## How the current split works

- `add_labels_IEEE()` (in the IEEE pipelines PR) adds `file_group` = rotor + torque, e.g. `r1b_torque05`: 40 groups of 10 recordings.
- `train_test_split_by_file()` in `common/classification.py` (on `main` still called `train_test_split_LIAS()`) makes one row per recording and splits those rows with scikit-learn's `train_test_split(stratify=file_group, test_size=0.2)`. Every window then follows its recording. The function raises an error if a recording ends up in both sets.

## Strategies checked

| Strategy | What it does | No contamination | Full coverage (fewest train / test recordings per combination) |
|---|---|---|---|
| A. Stratified split by recording (current) | 20% of recordings to test, stratified on `file_group`; 20 seeds | yes | yes (8 / 2) |
| B. Stratified 5-fold by recording | 5 folds with 2 recordings per combination each; every recording is tested once | yes | yes (8 / 2) |
| C. Hold out repetitions 9–10 | The same 2 repetitions of every combination are the test set; no seed | yes | yes (8 / 2) |
| D. Leave one torque out | Train on 7 torques, test on the 8th; 8 folds | yes | no: the held-out torque has no training recordings, by design |
| Control: split by window | Ignores recordings (wrong on purpose) | no: all 400 recordings on both sides | – |

The control shows the check catches leaks. A, B and C meet both rules.

- **A** is the quick check.
- **B** tests the same thing as A, but its score does not depend on which 2 recordings a seed picked. Use it to report results.
- **C** gives the same counts as A, but it would show drift only if the repetitions were recorded in order, and the dataset does not say.
- **D** answers a harder question: does the model work at a load it has never seen? Run it as an extra experiment, not as the main split.

## Comparison with LIAS

LIAS uses the same split function, with `file_group` = condition × speed. Its groups are uneven: 6 groups of 18 recordings and 3 groups of 8. At seed 67 the three 8-recording groups have only 1 test recording each: 1 broken bar at low speed, and 2 broken bars at low and medium speed. With 5-fold by recording, all 8 of them get tested across the folds.

## Caveats

- **Same rotor in train and test.** Each broken-bar count is a different physical rotor, so a model can learn the rotor instead of the broken bars. No split can fix this, because holding out a rotor removes its class from training.
- **Few test recordings per combination.** A single split has 2 per combination, so per-combination scores are coarse. B helps.
- **`rs_torque05_09` is noise only** (motor off, labelled healthy). At seed 67 it is in training. It lands in test for 3 of seeds 0–19.

## Running the notebook

It only reads `data/IEEE/labels.csv`, not the signal CSVs, so it runs in seconds with no GPU. `data/` is git-ignored: on another computer, copy `labels.csv` into `data/IEEE/` or run `IEEE/convert_IEEE_mat.py` first. Run it from `notebooks/`, like the other notebooks.

## Next steps

- [ ] Add a 5-fold split (B) next to `train_test_split_by_file()`, with the same stratification and overlap check.
- [ ] Decide on `rs_torque05_09`: keep it, drop it in `add_labels_IEEE()`, or keep it out of test only.
- [ ] Optional: a leave-one-torque-out (D) experiment.
- [ ] Find out whether the 10 repetitions were recorded back to back in one session.
