"""
Repeats the classification with several train-test split seeds, on the features saved in
data/features/ by the demo notebooks. No features are made here: only the linear SVM and
logistic regression, each on unscaled and scaled features, are trained and tested.

Used by the notebooks in ieee_seed_experiments/ and lias_seed_experiments/. Each result is
appended to results/<feature_type>.csv (relative to the notebook) as soon as it is done, so
a stopped notebook picks up where it left off when it is run again.
"""

import contextlib
import io
import os
import warnings

import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score

from IEEE.IEEE_constants import DURATION_MATCHED_WINDOWS, SIZE_MATCHED_WINDOWS
from IEEE.prepare_IEEE import add_labels_IEEE
from LIAS.LIAS_constants import WINDOW_SIZES as LIAS_WINDOW_SIZES
from LIAS.prepare_LIAS import add_labels_LIAS
from common.feature_files import feature_file_path, load_features
from common.classification import (train_test_split_by_file, scale_features,
                                   train_svc_model, train_log_reg_model)

SEEDS = (67, 42, 7)
TEST_SIZE = 0.2

# Per dataset: the runs, as (data/features/ folder, window size), and the labelling function
DATASETS = {
    "IEEE": ([("IEEE_duration_matched", w) for w in DURATION_MATCHED_WINDOWS] +
             [("IEEE_size_matched", w) for w in SIZE_MATCHED_WINDOWS], add_labels_IEEE),
    "LIAS": ([("LIAS", w) for w in LIAS_WINDOW_SIZES], add_labels_LIAS),
}

MODELS = {"Linear SVM": lambda X, y: train_svc_model(X, y, kernel="linear"),
          "Logistic regression": train_log_reg_model}
SCALINGS = ("Unscaled", "Scaled")

KEY = ["folder", "window_size", "seed", "model", "scaling"]


def results_path(feature_type: str) -> str:
    return os.path.join("results", f"{feature_type}.csv")


def fit_quietly(model: str, X_train, y_train):
    """
    Trains one of MODELS without its printouts and expected warnings. Returns the model and
    whether it converged (logistic regression often stops at max_iter on unscaled features).
    sklearn's FutureWarning about 'penalty' is dropped; any other warning is still shown.
    """
    with warnings.catch_warnings(record=True) as caught, contextlib.redirect_stdout(io.StringIO()):
        warnings.simplefilter("always")
        fitted = MODELS[model](X_train, y_train)

    converged = True
    for w in caught:
        if issubclass(w.category, ConvergenceWarning):
            converged = False
        elif not issubclass(w.category, FutureWarning):
            warnings.warn_explicit(w.message, w.category, w.filename, w.lineno)
    return fitted, converged


def run_seeds(dataset: str, feature_type: str, seeds=SEEDS, skip=()) -> pd.DataFrame:
    """
    Trains and tests every model, for every run and seed.

    Args:
        dataset (str): "IEEE" or "LIAS".
        feature_type (str): "tsfresh", "moment" or "mantis".
        seeds: The split seeds.
        skip: (folder, model, scaling) combinations not to train, e.g.
            ("IEEE_duration_matched", "Linear SVM", "Unscaled").

    Returns:
        pd.DataFrame: All results of feature_type, one row per (folder, window_size, seed,
        model, scaling), with the test accuracy and macro F1.
    """
    runs, add_labels = DATASETS[dataset]
    path = results_path(feature_type)
    done = set()
    if os.path.exists(path):
        done = set(pd.read_csv(path)[KEY].itertuples(index=False, name=None))

    for folder, window_size in runs:
        todo = [(seed, model, scaling) for seed in seeds for model in MODELS for scaling in SCALINGS
                if (folder, window_size, seed, model, scaling) not in done
                and (folder, model, scaling) not in skip]
        if not todo:
            print(f"{folder} {window_size}: already done")
            continue

        print(f"\n===== {feature_type} {folder} {window_size:,} =====")
        df = add_labels(load_features(feature_file_path(
            folder, feature_type, window_size), feature_type))

        for seed in dict.fromkeys(s for s, _, _ in todo):
            train_df, test_df = train_test_split_by_file(
                df, test_size=TEST_SIZE, seed=seed)
            X_train_scaled, y_train, X_test_scaled, y_test = scale_features(
                train_df, test_df, feature_type)
            data = {"Unscaled": (train_df.filter(regex=f"^{feature_type}_"),
                                 test_df.filter(regex=f"^{feature_type}_")),
                    "Scaled": (X_train_scaled, X_test_scaled)}

            for model, scaling in [(m, s) for sd, m, s in todo if sd == seed]:
                X_train, X_test = data[scaling]
                fitted, converged = fit_quietly(model, X_train, y_train)
                y_pred = fitted.predict(X_test)
                row = dict(zip(KEY, (folder, window_size, seed, model, scaling)),
                           accuracy=accuracy_score(y_test, y_pred),
                           macro_f1=f1_score(y_test, y_pred, average="macro"))
                print(f"  seed {seed}, {model}, {scaling}: accuracy {row['accuracy']:.3f}"
                      f"{'' if converged else '  (stopped at max_iter, not converged)'}")

                os.makedirs(os.path.dirname(path), exist_ok=True)
                pd.DataFrame([row]).to_csv(path, mode="a",
                                           header=not os.path.exists(path), index=False)

    return pd.read_csv(path)


def summarize(results: pd.DataFrame, metric: str = "accuracy") -> pd.DataFrame:
    """One row per run, model and scaling: the metric of each seed, then its mean and std."""
    table = results.pivot_table(index=["folder", "window_size", "model", "scaling"],
                                columns="seed", values=metric)
    table["mean"] = table.mean(axis=1)
    table["std"] = table.drop(columns="mean").std(axis=1)
    return table.round(3)
