"""
Functions to save the merged feature table of a run (the table rename_and_merge() returns)
to a CSV file and to load it back, so the TSFresh features and the MOMENT and Mantis
embeddings only have to be computed once. Not tied to a dataset.

The files go in data/features/<folder>/<feature_type>_w<window_size>.csv, e.g.
data/features/LIAS/moment_w1024.csv. data/ is not committed (see .gitignore).
"""

import os

import numpy as np
import pandas as pd

from common.feature_merging import FEATURE_TYPES, KEY_COLUMNS, LABEL_COLUMNS

# Relative to the notebooks/ folder, like LIAS_DATA_PATH and IEEE_DATA_PATH
FEATURES_PATH = "../data/features"

# The number type of the features of each method. MOMENT and Mantis give float32 numbers and
# TSFresh float64. A CSV does not store the type, so load_features() reads each one back as
# this type; as float64, MOMENT and Mantis numbers would not be exactly the ones saved.
FEATURE_DTYPES = {"tsfresh": np.float64, "moment": np.float32, "mantis": np.float32}


def feature_file_path(folder: str, feature_type: str, window_size: int) -> str:
    """
    Returns the path of the CSV file of one run.

    Args:
        folder (str): The folder for the dataset and the version of the windows, e.g. "LIAS",
            "IEEE_duration_matched" or "IEEE_size_matched".
        feature_type (str): "tsfresh", "moment" or "mantis".
        window_size (int): The window size of the run, in samples.

    Returns:
        str: e.g. "../data/features/LIAS/moment_w1024.csv".
    """
    if feature_type not in FEATURE_TYPES:
        raise ValueError(f"feature_type must be one of {FEATURE_TYPES}, not '{feature_type}'.")
    return os.path.join(FEATURES_PATH, folder, f"{feature_type}_w{window_size}.csv")


def _feature_columns(df: pd.DataFrame, feature_type: str) -> list:
    """Checks that df looks like a merged table of feature_type and returns its feature columns."""
    if feature_type not in FEATURE_TYPES:
        raise ValueError(f"feature_type must be one of {FEATURE_TYPES}, not '{feature_type}'.")
    missing = [col for col in KEY_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"The table has no {missing} column(s).")
    labels_present = [col for col in LABEL_COLUMNS if col in df.columns]
    if labels_present:
        raise ValueError(f"The table has the label column(s) {labels_present}. Only the merged table "
                         "(before add_labels_LIAS() or add_labels_IEEE()) is saved.")

    feature_cols = [col for col in df.columns if col not in KEY_COLUMNS]
    wrong_name = [col for col in feature_cols if not str(col).startswith(f"{feature_type}_")]
    if wrong_name or not feature_cols:
        raise ValueError(f"Expected only '{feature_type}_...' feature columns after {KEY_COLUMNS}, "
                         f"found e.g. {wrong_name[:3]}. Is it really a {feature_type} table?")
    return feature_cols


def save_features(df_merged: pd.DataFrame, path: str, feature_type: str) -> None:
    """
    Saves the merged feature table of one run to a CSV file.

    The table is written to a temporary file first and only renamed to path once it is
    complete, so a run that is interrupted never leaves a half-written file behind.

    Args:
        df_merged (pd.DataFrame): The table returned by rename_and_merge(): file_name,
            window_num and the features, one row per window.
        path (str): Where to save it, from feature_file_path().
        feature_type (str): "tsfresh", "moment" or "mantis".

    Raises:
        ValueError: If the table has no file_name or window_num column, has a label column,
            has columns that are not features of feature_type, or its features are not of the
            type in FEATURE_DTYPES (then they could not be read back exactly).
    """
    feature_cols = _feature_columns(df_merged, feature_type)
    wrong_type = df_merged[feature_cols].dtypes[df_merged[feature_cols].dtypes != FEATURE_DTYPES[feature_type]]
    if len(wrong_type):
        raise ValueError(f"{feature_type} features should be {np.dtype(FEATURE_DTYPES[feature_type])}, "
                         f"but e.g. {wrong_type.index[0]} is {wrong_type.iloc[0]}.")

    os.makedirs(os.path.dirname(path), exist_ok=True)
    temporary_path = path + ".tmp"
    df_merged.to_csv(temporary_path, index=False)
    os.replace(temporary_path, path)

    print(f"Saved {len(df_merged):,} windows x {len(feature_cols):,} features "
          f"({os.path.getsize(path) / 1e6:,.0f} MB) to {path}")


def load_features(path: str, feature_type: str) -> pd.DataFrame:
    """
    Loads the merged feature table of one run, saved by save_features().

    The numbers are read back exactly as they were saved: each feature as its type in
    FEATURE_DTYPES, and with pandas' "round_trip" reader, because the default reader can
    change the last digit of a number.

    Args:
        path (str): The CSV file, from feature_file_path().
        feature_type (str): "tsfresh", "moment" or "mantis".

    Returns:
        pd.DataFrame: The same table as the one saved: file_name, window_num and the features.

    Raises:
        ValueError: If the file does not look like a merged table of feature_type.
    """
    columns = pd.read_csv(path, nrows=0).columns
    dtypes = {"file_name": str, "window_num": np.int64}
    dtypes.update({col: FEATURE_DTYPES[feature_type] for col in columns if col not in KEY_COLUMNS})

    df_merged = pd.read_csv(path, dtype=dtypes, float_precision="round_trip")
    feature_cols = _feature_columns(df_merged, feature_type)

    print(f"Loaded {len(df_merged):,} windows x {len(feature_cols):,} features "
          f"({df_merged['file_name'].nunique()} recordings) from {path}")
    return df_merged
