"""
Constants for the experiments pertaining to the IEEE broken-rotor-bar dataset.
"""

import os

IEEE_DATA_PATH = "../data/IEEE"
IEEE_SIGNALS_PATH = os.path.join(IEEE_DATA_PATH, "signals")
IEEE_LABELS_PATH = os.path.join(IEEE_DATA_PATH, "labels.csv")
SAMPLE_COL, ISA_COL, ISB_COL, ISC_COL = 0, 1, 2, 3

# Sampling rate of the recordings, in Hz. The CSVs keep it (no resampling).
SAMPLE_RATE = 50_000

# The motor is off until ~2.0 s, then starts up (until ~3.0 s in rs_torque15_10); windows start at 3.2 s (50 kHz)
STEADY_STATE_START = 160_000

# The window sizes of the experiments, in samples at 50 kHz, all with 50% overlap.
# Duration-matched: as long as the LIAS windows of 512, 1024 and 2048 samples (0.36, 0.72 and 1.43 s),
# i.e. 35 x 512, 35 x 1024 and 35 x 2048 samples.
DURATION_MATCHED_WINDOWS = (17_920, 35_840, 71_680)
# Size-matched: as many samples as the LIAS windows (10, 20 and 41 ms at 50 kHz).
SIZE_MATCHED_WINDOWS = (512, 1024, 2048)
# From STEADY_STATE_START to the end (841,000 samples), a recording has 92, 45 and 22 duration-matched
# windows, but 3,284, 1,641 and 820 size-matched ones, too many to embed and train on. The size-matched
# runs keep the first 92 windows for every size (as many as the 17,920-sample windows give), so they all
# train on the same number of windows. They cover the first 0.48, 0.95 and 1.9 s of each recording.
SIZE_MATCHED_MAX_WINDOWS = {512: 92, 1024: 92, 2048: 92}
