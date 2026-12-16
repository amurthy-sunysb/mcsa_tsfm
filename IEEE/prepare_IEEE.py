"""
We have all the functions needed to load the IEEE broken-rotor-bar CSV files
(produced by convert_IEEE_mat.py), prepare them for feature extraction, and label
the windows with their motor condition once the three phases are merged, as for LIAS.
"""

import os

import pandas as pd
from tqdm import tqdm

from IEEE.IEEE_constants import (IEEE_SIGNALS_PATH, IEEE_LABELS_PATH, SAMPLE_COL, ISA_COL, ISB_COL, ISC_COL,
                                 STEADY_STATE_START)
from common.windowing import create_overlapping_windows, downsample_data

# Every window is averaged down to this many values, unless process_single_file() gets downsample=False.
# MOMENT cannot take more than 512. A 1024-sample window is averaged in pairs (2 samples per value),
# a 35,840-sample one 70 at a time.
WINDOW_VALUES = 512


def process_single_file(filename: str, window_size: int, overlap: int,
                        max_windows: int | None = None,
                        start_sample: int = STEADY_STATE_START,
                        downsample: bool = True) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Processes a single IEEE CSV file, extracts 'isa', 'isb', and 'isc' signals,
    creates overlapping windows, and downsamples them (unless downsample is False).

    The windows do not carry their label: add_labels_IEEE() adds it after the phases
    are merged, so rename_and_merge() cannot mistake it for a feature.

    Args:
        filename (str): The name of the CSV file to process.
        window_size (int): The size of the overlapping windows, in samples at 50 kHz. Must be a
            multiple of 512, e.g. 35,840 (35 x 1024), which covers 0.72 s like a LIAS window.
        overlap (int): The number of samples by which windows overlap.
        max_windows (int | None): Keep only the first this-many windows per signal (None keeps all).
        start_sample (int): Skip samples before this one, i.e. the motor-off and startup part.
        downsample (bool): Average each window down to 512 values (True), or keep all its
            window_size samples (False, used for Mantis at full resolution).

    Returns:
        tuple[list[dict], list[dict], list[dict]]: Three lists for 'isa', 'isb', and 'isc'.
        Each list contains dictionaries with 'data' (the window, averaged down to 512 values
        unless downsample is False) and 'metadata'.
    """
    if window_size % WINDOW_VALUES != 0:
        raise ValueError(f"Invalid window size {window_size}: it must be a multiple of {WINDOW_VALUES}, "
                         f"e.g. 1024 or 35,840 (35 x 1024, 0.72 s at 50 kHz).")
    downsample_factor = window_size // WINDOW_VALUES

    df = pd.read_csv(os.path.join(IEEE_SIGNALS_PATH, filename), header=None,
                     usecols=[SAMPLE_COL, ISA_COL, ISB_COL, ISC_COL])
    df.columns = ["sample", "isa", "isb", "isc"]

    # Column 0 holds the original sample number, so this also works for CSVs exported with --start
    df = df[df["sample"] >= start_sample].drop(
        columns="sample").reset_index(drop=True)
    if len(df) < window_size:
        raise ValueError(f"{filename} has {len(df)} samples from sample {start_sample} on, "
                         f"fewer than one window ({window_size}). Re-export it with --start {start_sample}.")

    # A full steady-state recording (841,000 samples from sample 160,000) has 1,641 windows at 1024/512
    # and 45 at 35,840/17,920; only read as many samples as the kept windows need
    if max_windows is not None:
        df = df.iloc[: window_size +
                     (max_windows - 1) * (window_size - overlap)]

    outputs = {}
    for signal_type in df.columns:
        raw_windows = create_overlapping_windows(
            df[signal_type], window_size=window_size, overlap=overlap)
        outputs[signal_type] = [
            {"data": downsample_data(window, downsample_factor) if downsample else window,
             "metadata": {"file_name": filename,
                          "window_num": i,
                          "window_size": window_size,
                          "overlap": overlap,
                          "signal_type": signal_type}}
            for i, window in enumerate(raw_windows)
        ]

    return outputs["isa"], outputs["isb"], outputs["isc"]


def process_all_IEEE_files(window_size: int, overlap: int,
                           max_windows: int | None = None,
                           start_sample: int = STEADY_STATE_START) -> tuple[list[dict], list[dict], list[dict]]:
    """
    Processes every recording listed in labels.csv.

    Args:
        window_size (int): The size of the overlapping windows.
        overlap (int): The number of samples by which windows overlap.
        max_windows (int | None): Keep only the first this-many windows per signal per file.
        start_sample (int): Skip samples before this one, i.e. the motor-off and startup part.

    Returns:
        tuple[list[dict], list[dict], list[dict]]: Three lists containing processed
        windows and metadata for 'isa', 'isb', and 'isc' signals respectively.
    """
    file_list = sorted(load_IEEE_labels()["file_name"])
    print(f"Found {len(file_list)} files")

    all_a, all_b, all_c = [], [], []
    for filename in tqdm(file_list, desc="Processing files"):
        a, b, c = process_single_file(filename, window_size, overlap, max_windows, start_sample)
        all_a.extend(a)
        all_b.extend(b)
        all_c.extend(c)

    return all_a, all_b, all_c


def load_IEEE_labels() -> pd.DataFrame:
    """
    Loads labels.csv.

    Returns:
        pd.DataFrame: One row per recording with file_name, condition, broken_bars,
        load, repetition, class and source_file.
    """
    return pd.read_csv(IEEE_LABELS_PATH)


def add_labels_IEEE(df: pd.DataFrame) -> pd.DataFrame:
    """
    Labels the windows of the IEEE recordings with their motor condition. The IEEE
    analogue of add_labels_LIAS(): call it on the merged table, after rename_and_merge().

    The labels come from labels.csv (written by convert_IEEE_mat.py). Two columns are
    added: 'class' (1 = healthy, 2 to 5 = 1 to 4 broken bars) and 'file_group'
    (condition and load, e.g. 'r1b_torque05'), which train_test_split_by_file()
    stratifies on.

    Args:
        df (pd.DataFrame): One row per window, with a 'file_name' column, e.g. the table
            returned by rename_and_merge().

    Returns:
        pd.DataFrame: A copy of df with the 'class' and 'file_group' columns added.

    Raises:
        ValueError: If df has no 'file_name' column, or a file in df is not in labels.csv.
    """
    if "file_name" not in df.columns:
        raise ValueError("df has no 'file_name' column.")

    labels = load_IEEE_labels()
    file_to_class_map = dict(zip(labels["file_name"], labels["class"]))
    file_to_group_map = dict(zip(labels["file_name"], labels["condition"] + "_" + labels["load"]))

    # The converter writes every CSV and its labels.csv row together, so a file without
    # a label means the two are out of step
    unknown = sorted(set(df["file_name"]) - set(file_to_class_map))
    if unknown:
        raise ValueError(f"{len(unknown)} file(s) are not in labels.csv, e.g. {unknown[:3]}. "
                         "Re-run convert_IEEE_mat.py.")

    df_labelled = df.copy()
    df_labelled["class"] = df_labelled["file_name"].map(file_to_class_map)
    df_labelled["file_group"] = df_labelled["file_name"].map(file_to_group_map)

    print(f"Kept {df_labelled['file_name'].nunique()} labelled files ({len(df_labelled)} windows).")
    return df_labelled


def main():
    # A sample run
    WINDOW_SIZE = 1024
    OVERLAP = int(WINDOW_SIZE / 2)

    all_a, all_b, all_c = process_all_IEEE_files(
        WINDOW_SIZE, OVERLAP, max_windows=100)

    print(f"Total processed windows for 'isa': {len(all_a)}")
    print(f"Total processed windows for 'isb': {len(all_b)}")
    print(f"Total processed windows for 'isc': {len(all_c)}")


if __name__ == "__main__":
    main()
