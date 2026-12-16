"""
Missing-data experiments: part of the data is left out of training but kept in the test set, to see
what the models do with data they have never seen. A holdout is (column, value):

- ("class", 3): a broken-bar class (IEEE: 2-5 = 1-4 broken bars, LIAS: 2-3 = 1-2 broken bars). The
  model cannot predict a class it never saw, so the question is what it calls those windows instead:
  healthy (a missed fault) or a neighbouring number of broken bars.
- ("setting", "torque20"): an operating setting, the part of file_group after the condition: the IEEE
  load ('r1b_torque20' -> 'torque20') or the LIAS speed ('healthy_low' -> 'low'). Can the model still
  classify windows from a load or speed it has not trained on?
- None: nothing left out, the baseline.

Every run uses one split, made with SPLIT_SEED (by recording, stratified on file_group, as in the seed
experiments). The held-out windows are only dropped from the training set afterwards, so every holdout
is tested on the same test set. The scaler is fit on what remains of the training set.

Used by the notebooks in missing_data_experiments/. Each result is appended to
results/<dataset>_<feature_type>.csv as soon as it is done, so a rerun only does what is missing.
"""

import os

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score

from common.classification import scale_features, train_test_split_by_file
from common.feature_files import feature_file_path, load_features
from common.seed_experiments import DATASETS, MODELS, SCALINGS, TEST_SIZE, fit_quietly

SPLIT_SEED = 67   # the seed of the demo notebooks

# The columns that identify one result; a rerun skips every combination already in the file
KEY = ["folder", "window_size", "holdout", "model", "scaling"]


def holdout_name(holdout) -> str:
    """None -> 'none', ("class", 3) -> 'class=3'."""
    return "none" if holdout is None else f"{holdout[0]}={holdout[1]}"


# ---------------------------------------------------------------------------
# Results file
# ---------------------------------------------------------------------------

def results_file(dataset: str, feature_type: str) -> str:
    return os.path.join("results", f"{dataset.lower()}_{feature_type}.csv")


def finished_results(path: str) -> set:
    """The KEY values of the results already in the file, as tuples."""
    if not os.path.exists(path):
        return set()
    return set(pd.read_csv(path)[KEY].itertuples(index=False, name=None))


def append_result(path: str, result: dict) -> None:
    """Adds one result to the file, with the header if the file is new."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pd.DataFrame([result]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)


# ---------------------------------------------------------------------------
# The steps of one experiment
# ---------------------------------------------------------------------------

def load_labelled_windows(dataset: str, feature_type: str, folder: str, window_size: int) -> pd.DataFrame:
    """Loads the saved features of one run and adds 'class', 'file_group' and 'setting'."""
    add_labels = DATASETS[dataset][1]
    windows = add_labels(load_features(feature_file_path(folder, feature_type, window_size), feature_type))
    windows["setting"] = windows["file_group"].str.rsplit("_", n=1).str[1]   # 'r1b_torque20' -> 'torque20'
    return windows


def leave_out(train_windows: pd.DataFrame, test_windows: pd.DataFrame, holdout):
    """
    Removes the held-out windows from the training set. The test set is not changed.

    Returns:
        tuple: the training windows that are kept, and a boolean array marking the test windows
        that belong to the holdout (all False for holdout None).
    """
    if holdout is None:
        return train_windows, np.zeros(len(test_windows), dtype=bool)

    column, value = holdout
    is_heldout = (test_windows[column] == value).to_numpy()
    if not is_heldout.any():
        raise ValueError(f"No test windows with {column} = {value!r}. "
                         f"Values: {sorted(test_windows[column].unique())}")
    return train_windows[train_windows[column] != value], is_heldout


def feature_sets(train_windows: pd.DataFrame, test_windows: pd.DataFrame, feature_type: str):
    """
    Returns {"Unscaled": (X_train, X_test), "Scaled": (X_train, X_test)}, y_train and y_test.
    The scaler is fit on train_windows only.
    """
    X_train_scaled, y_train, X_test_scaled, y_test = scale_features(train_windows, test_windows, feature_type)
    feature_columns = f"^{feature_type}_"
    features = {"Unscaled": (train_windows.filter(regex=feature_columns), test_windows.filter(regex=feature_columns)),
                "Scaled": (X_train_scaled, X_test_scaled)}
    return features, y_train, y_test.to_numpy()


def score(y_test: np.ndarray, y_pred: np.ndarray, is_heldout: np.ndarray, classes) -> dict:
    """
    accuracy and macro_f1 on the whole test set, seen_accuracy on the windows of data the model
    trained on, heldout_accuracy on the held-out windows, and heldout_as_<c>: the share of the
    held-out windows predicted as class c (NaN when nothing is held out).
    """
    seen = ~is_heldout
    has_heldout = is_heldout.any()
    scores = {"accuracy": accuracy_score(y_test, y_pred),
              "macro_f1": f1_score(y_test, y_pred, average="macro", zero_division=0),
              "seen_accuracy": accuracy_score(y_test[seen], y_pred[seen]),
              "heldout_accuracy": accuracy_score(y_test[is_heldout], y_pred[is_heldout]) if has_heldout else np.nan}
    for c in classes:
        scores[f"heldout_as_{c}"] = (y_pred[is_heldout] == c).mean() if has_heldout else np.nan
    return scores


# ---------------------------------------------------------------------------
# Running the experiments
# ---------------------------------------------------------------------------

def run_missing(dataset: str, feature_type: str, runs, holdouts,
                models=tuple(MODELS), scalings=SCALINGS) -> pd.DataFrame:
    """
    Trains on the training set without the held-out windows and tests on the full test set, for
    every run, holdout, model and scaling that is not in the results file yet.

    Args:
        dataset (str): "IEEE" or "LIAS".
        feature_type (str): "tsfresh", "moment" or "mantis".
        runs: (data/features/ folder, window size) runs, e.g. [("IEEE_duration_matched", 35840)].
        holdouts: None or (column, value) holdouts, column "class" or "setting".
        models, scalings: The model names (keys of MODELS) and scalings.

    Returns:
        pd.DataFrame: All results of this dataset and feature_type, one row per KEY, with the
        scores from score().
    """
    path = results_file(dataset, feature_type)
    finished = finished_results(path)

    for folder, window_size in runs:
        # The (holdout, model, scaling) combinations of this run that are not in the file yet
        pending = [(holdout, model, scaling) for holdout in holdouts for model in models for scaling in scalings
                   if (folder, window_size, holdout_name(holdout), model, scaling) not in finished]
        if not pending:
            print(f"{folder} {window_size}: already done")
            continue

        print(f"\n===== {feature_type} {folder} {window_size:,} =====")
        windows = load_labelled_windows(dataset, feature_type, folder, window_size)
        classes = sorted(windows["class"].unique())
        all_train_windows, test_windows = train_test_split_by_file(windows, test_size=TEST_SIZE, seed=SPLIT_SEED)

        for holdout in dict.fromkeys(holdout for holdout, _, _ in pending):
            train_windows, is_heldout = leave_out(all_train_windows, test_windows, holdout)
            print(f"Holdout {holdout_name(holdout)}: training on {len(train_windows):,} of "
                  f"{len(all_train_windows):,} windows, {is_heldout.sum():,} held-out test windows")
            features, y_train, y_test = feature_sets(train_windows, test_windows, feature_type)

            for model, scaling in [(m, s) for h, m, s in pending if h == holdout]:
                X_train, X_test = features[scaling]
                fitted, converged = fit_quietly(model, X_train, y_train)
                scores = score(y_test, fitted.predict(X_test), is_heldout, classes)

                print(f"  {model}, {scaling}: accuracy {scores['accuracy']:.3f}, "
                      f"seen {scores['seen_accuracy']:.3f}, held out {scores['heldout_accuracy']:.3f}"
                      f"{'' if converged else '  (stopped at max_iter, not converged)'}")
                append_result(path, {**dict(zip(KEY, (folder, window_size, holdout_name(holdout), model, scaling))),
                                     **scores})

    return pd.read_csv(path)


def summarize_missing(results: pd.DataFrame) -> pd.DataFrame:
    """One row per run, holdout, model and scaling, with every metric."""
    return results.set_index(KEY).sort_index().round(3)
