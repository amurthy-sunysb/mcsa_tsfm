"""
What the missing-data notebooks run, per dataset. Edit freely: a rerun only does what is not in
the results file yet. Restart the notebook's kernel after an edit, so it imports the new values.

- runs: (data/features/ folder, window size)
- holdouts: None (the baseline, nothing left out), ("class", c) or ("setting", value)
- scalings: "Scaled" and/or "Unscaled"
"""

CONFIGS = {
    "IEEE": {
        "runs": [("IEEE_duration_matched", 35840),
                 ("IEEE_duration_matched", 71680),
                 ("IEEE_size_matched", 2048)],
        "holdouts": [None,
                     ("class", 2), ("class", 3), ("class", 4), ("class", 5),                 # 1, 2, 3, 4 broken bars
                     ("setting", "torque05"), ("setting", "torque20"), ("setting", "torque40")],   # loads
        "scalings": ("Scaled",),
    },
    "LIAS": {
        "runs": [("LIAS", 1024),
                 ("LIAS", 2048)],
        "holdouts": [None,
                     ("class", 2), ("class", 3),                                     # 1, 2 broken bars
                     ("setting", "low"), ("setting", "med"), ("setting", "high")],   # speeds
        "scalings": ("Scaled",),
    },
}
