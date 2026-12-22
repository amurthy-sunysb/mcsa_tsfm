# Missing-data experiments: summary of results

Results as of 2026-12-22, from `results/*.csv`. Every run uses the same train/test split (seed 67, whole recordings on one side, balanced across rotor and setting), scaled features, and two models: a linear SVM and logistic regression.

## How to read the tables

Each row is one feature type at one window size. Each cell is a separate run that leaves one thing out of training. The test set is the same in every run.

- **Nothing left out:** accuracy on the whole test set when the model trains on everything. This is the reference.
- **Unseen fault called healthy:** one run per fault type, each leaving that number of broken bars out of training at every load or speed. The cell shows the share of the left-out fault's test windows that the model called healthy (a missed fault). It averages every fault-type run with both models: 8 values for IEEE (1–4 broken bars × 2 models) and 4 for LIAS (1–2 broken bars × 2 models). The worst of those values is in brackets. The run with nothing left out and the load or speed runs are not included: the first has no left-out windows, and in the others some left-out windows really are healthy.
- **Load or speed left out:** one run per column. Training loses every recording at that load (IEEE) or speed (LIAS), for all rotors. All other loads or speeds, and all classes, stay in. The cell shows accuracy on the test windows at that load or speed only:
  - IEEE: 10 test recordings, 2 from each of the 5 rotors.
  - LIAS: 6 test recordings at low speed, 9 at medium and 12 at high.

Where a cell shows a range, it runs from the weaker model to the stronger one. A single number means both models scored the same.

## IEEE

Loads run from 0.5 to 4.0 Nm, so 2.0 Nm is in the middle of the range and 0.5 and 4.0 Nm are the two ends.

- **Duration-matched windows** (35,840 and 71,680 samples, 0.72 s and 1.43 s at 50 kHz) cover the same time as LIAS windows of 1,024 and 2,048 samples.
- **Size-matched windows** (2,048 samples, 0.04 s) have the same number of samples as a 2,048-sample LIAS window.

All windows are averaged down to 512 values before the features are computed.

| Features | Window (samples) | Nothing left out | Unseen fault called healthy | 0.5 Nm left out | 2.0 Nm left out | 4.0 Nm left out |
|---|---|---|---|---|---|---|
| Mantis | 35,840 (duration-matched) | 0.96–0.97 | 7% (17%) | 0.72–0.81 | 0.95–0.96 | 0.60–0.66 |
| Mantis | 71,680 (duration-matched) | 0.93–0.94 | 4% (10%) | 0.75–0.77 | 0.90–0.93 | 0.56–0.63 |
| Mantis | 2,048 (size-matched) | 0.99 | 5% (19%) | 0.73–0.83 | 0.94–0.95 | 0.97–0.98 |
| MOMENT | 35,840 (duration-matched) | 0.97–0.99 | 11% (45%) | 0.48–0.55 | 0.95–0.97 | 0.76–0.82 |
| MOMENT | 71,680 (duration-matched) | 0.80–0.85 | 14% (51%) | 0.45–0.55 | 0.75–0.77 | 0.51–0.57 |
| MOMENT | 2,048 (size-matched) | 0.93–0.95 | 20% (58%) | 0.24–0.31 | 0.90–0.93 | 0.76–0.83 |
| TSFresh | 35,840 (duration-matched) | 0.95–0.97 | 15% (66%) | 0.72–0.77 | 0.95–0.97 | 0.64–0.70 |
| TSFresh | 71,680 (duration-matched) | 0.96–0.98 | 9% (33%) | 0.74–0.91 | 0.92–0.98 | 0.46–0.53 |
| TSFresh | 2,048 (size-matched) | 0.68–0.71 | 18% (27%) | 0.22–0.24 | 0.69–0.70 | 0.45–0.48 |

## LIAS

Speeds are low, medium and high, so medium is in the middle and low and high are the two ends.

| Features | Window (samples) | Nothing left out | Unseen fault called healthy | Low speed left out | Medium speed left out | High speed left out |
|---|---|---|---|---|---|---|
| Mantis | 1,024 | 1.00 | 42% (81%) | 0.17* | 0.44* | 0.33* |
| Mantis | 2,048 | 1.00 | 40% (81%) | 0.49–0.83 | 0.44–0.94 | 0.47–0.69 |
| MOMENT | 1,024 | 1.00 | 95% (98%) | 0.25–0.34 | 0.97–0.99 | 0.72–0.73 |
| MOMENT | 2,048 | 0.99 | 40% (46%) | 0.58–0.71 | 0.51–0.56 | 0.36–0.43 |
| TSFresh | 1,024 | 1.00 | 49% (100%) | 0.91–1.00 | 0.56–0.85 | 0.67 |
| TSFresh | 2,048 | 1.00 | 47% (100%) | 0.94–1.00 | 1.00 | 0.56–0.79 |

\* Every window at that speed got the same answer. The score is just the share of that class among the test windows at that speed, so it shows nothing was learned.

## Findings

- **The models do well on conditions they trained on.** With nothing left out, most runs score 0.93–1.00. When a fault type is left out, accuracy on the remaining classes stays at 0.92–1.00 in those runs. Two runs are weak even with nothing left out: IEEE MOMENT at 71,680 samples (0.80–0.85) and IEEE TSFresh at 2,048 samples (0.68–0.71).
- **On IEEE, a load in the middle is easy and the two ends are hard.** Leaving out 2.0 Nm costs little, because the model has trained on loads on both sides of it. Leaving out 0.5 or 4.0 Nm usually drops accuracy to between 0.45 and 0.83, because the model has only seen loads on one side. Training data needs to cover the whole load range the motor will run at.
- **On LIAS, an unseen speed is harder still, except with TSFresh.** Mantis at 1,024 samples gives every window at an unseen speed the same answer. TSFresh is the most reliable on low and medium speed (0.91–1.00 on low; 1.00 on medium at 2,048 samples).
- **On IEEE, an unseen fault is still mostly called a fault. On LIAS it is often called healthy.**
  - IEEE: on average only 4–20% of the windows are called healthy.
  - LIAS: on average 40–95%. MOMENT at 1,024 samples calls 95% of an unseen fault healthy.
- **Mantis may be telling the IEEE rotors apart rather than counting broken bars.** In all three IEEE window sizes, Mantis mistakes 1 broken bar for 4 (and 4 for 1), and 2 for 3 (and 3 for 2). It also scores 0.99 on the 2,048-sample windows. Those are only 0.04 s long, too short to show the frequency changes a broken bar causes near the 60 Hz line. Each number of broken bars is a different physical rotor, so this needs checking before trusting the IEEE accuracies.

Each result comes from a single split with few test recordings (2 per rotor and load for IEEE), so single numbers are rough. The patterns that repeat across window sizes are the ones to trust.
