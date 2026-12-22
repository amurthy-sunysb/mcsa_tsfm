# Missing-data experiments: fault types left out

Results as of 2026-12-22, from `results/*.csv`. Every run uses the same train/test split (seed 67, whole recordings on one side, balanced across rotor and setting), scaled features, and two models: a linear SVM and logistic regression. For the runs that leave out a load or speed, see `settings_results_summary.md`.

## How to read the tables

Each row is one feature type at one window size. Each "left out" column is one run:

- **What was left out:** every training recording with that number of broken bars, at every load (IEEE) or speed (LIAS).
- **What stayed in:** all other classes, at all loads or speeds.
- **What was tested:** the same test set as in every other run. The left-out fault's test windows are scored here: 16 recordings for IEEE (2 per load) and 9 (1 bar) or 6 (2 bars) for LIAS.

A model can never give the right answer for a class it has not seen, so each cell shows what it called those test windows instead:

- the answer it gave most often, with its share of the windows;
- the share it called healthy, which is a missed fault. When healthy is the most common answer, it appears once.

**Accuracy on the other classes** is accuracy on the test windows of the classes the model did train on, across all of that row's runs.

Where a cell shows a range, it runs from one model to the other. A single number means both models gave the same result.

## IEEE

The classes are healthy and 1, 2, 3 or 4 broken bars.

- **Duration-matched windows** (35,840 and 71,680 samples, 0.72 s and 1.43 s at 50 kHz) cover the same time as LIAS windows of 1,024 and 2,048 samples.
- **Size-matched windows** (2,048 samples, 0.04 s) have the same number of samples as a 2,048-sample LIAS window.

| Features | Window (samples) | 1 bar left out | 2 bars left out | 3 bars left out | 4 bars left out | Accuracy on the other classes |
|---|---|---|---|---|---|---|
| Mantis | 35,840 (duration-matched) | 4 bars 82–92%; healthy 8–17% | 3 bars 94–97%; healthy 3–6% | 2 bars 93–94%; healthy 5–7% | 1 bar 90–97%; healthy 3–4% | 0.95–1.00 |
| Mantis | 71,680 (duration-matched) | 4 bars 88–98%; healthy 1–10% | 3 bars 99%; healthy 1% | 2 bars 93–97%; healthy 3–7% | 1 bar 92–95%; healthy 5% | 0.93–0.99 |
| Mantis | 2,048 (size-matched) | 4 bars 95–98%; healthy 2–5% | 3 bars 100%; healthy 0% | 2 bars 100%; healthy 0% | 1 bar 79–80%; healthy 15–19% | 0.99–1.00 |
| MOMENT | 35,840 (duration-matched) | 2 bars 38–50%; healthy 25–45% | 3 bars 63–67%; healthy 2–4% | 4 bars 51–53%; healthy 2% | 3 bars 85%; healthy 1–4% | 0.97–1.00 |
| MOMENT | 71,680 (duration-matched) | 2 bars 36–46%; healthy 30–51% | 3 bars 56–58%; healthy 6–7% | 4 bars 35–40%; healthy 5% | 3 bars 70–73%; healthy 2–4% | 0.81–0.92 |
| MOMENT | 2,048 (size-matched) | healthy 38–58% | 3 bars 95–96%; healthy 4–5% | 2 bars 95%; healthy 1–2% | 3 bars 34–43%; healthy 22–30% | 0.92–0.99 |
| TSFresh | 35,840 (duration-matched) | healthy 43–66% | 3 bars 90–93%; healthy 1–2% | 2 bars 92–96%; healthy 0–1% | 3 bars 78–81%; healthy 2% | 0.95–0.99 |
| TSFresh | 71,680 (duration-matched) | 2 bars 47–65%; healthy 10–33% | 3 bars 82–91%; healthy 0% | 2 bars 96–98%; healthy 0% | 3 bars 57–58%; healthy 9–18% | 0.96–1.00 |
| TSFresh | 2,048 (size-matched) | 4 bars 51–55%; healthy 23–27% | 3 bars 68–69%; healthy 18–19% | 2 bars 79–80%; healthy 8–10% | 1 bar 61–65%; healthy 17–20% | 0.71–0.82 |

## LIAS

The classes are healthy and 1 or 2 broken bars. With one fault type left out, the model has only two answers left: healthy or the other fault.

| Features | Window (samples) | 1 bar left out | 2 bars left out | Accuracy on the other classes |
|---|---|---|---|---|
| Mantis | 1,024 | 2 bars 82–92%; healthy 8–18% | healthy 61–81% | 1.00 |
| Mantis | 2,048 | 2 bars 100%; healthy 0% | healthy 78–81% | 1.00 |
| MOMENT | 1,024 | healthy 98% | healthy 90–92% | 1.00 |
| MOMENT | 2,048 | 2 bars 62–68%; healthy 32–38% | 1 bar 54–57%; healthy 43–46% | 0.99–1.00 |
| TSFresh | 1,024 | 2 bars 100%; healthy 0% | healthy 96–100% | 1.00 |
| TSFresh | 2,048 | 2 bars 100%; healthy 0% | healthy 89–100% | 1.00 |

## Findings

- **Leaving out one fault type barely hurts the others.** Accuracy on the classes the model trained on stays at 0.92–1.00, except in the two runs that are weak to begin with: IEEE MOMENT at 71,680 samples (0.81–0.92) and IEEE TSFresh at 2,048 samples (0.71–0.82).
- **On IEEE, 2 and 3 broken bars are the expected neighbours.** When 2 bars is left out, every run calls it 3 bars (56–100%). When 3 bars is left out, most runs call it 2 bars; MOMENT's duration-matched runs call it 4 bars instead.
- **On IEEE, 1 broken bar is the fault most often missed, except by Mantis.** It is the mildest fault, closest to healthy. MOMENT and TSFresh call 10–66% of its windows healthy, depending on the run; Mantis calls only 1–17% healthy.
- **Mantis pairs 1 broken bar with 4.** In all three IEEE window sizes, it calls 1 bar "4 bars" (82–98%) and 4 bars "1 bar" (79–97%). TSFresh does the same at 2,048 samples. 1 bar should look closer to healthy or 2 bars than to 4. Each number of broken bars is a different physical rotor, so the features may be telling rotors apart rather than counting broken bars.
- **On LIAS, an unseen 2-bar fault is mostly missed.** Most runs call it healthy: Mantis 61–81%, MOMENT 90–92% at 1,024 samples, TSFresh 89–100%. An unseen 1-bar fault is called 2 bars by Mantis and TSFresh (82–100%), but MOMENT at 1,024 samples calls 98% of it healthy.

Each result comes from a single split with few test recordings, so single numbers are rough. The patterns that repeat across window sizes are the ones to trust.
