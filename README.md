# mcsa_tsfm
Applying Time Series Foundation Models for Motor Current Signature Analysis

## Setup

The environment is managed with [uv](https://docs.astral.sh/uv/). From the repo root:

```bash
uv sync
```

This creates `.venv` with the exact versions in `uv.lock`. Select that environment as the Jupyter kernel to run the notebooks in `notebooks/`.

If you set up the environment before the pandas change below, run `uv sync` again so pandas is downgraded to 2.3.x.

### Dependency notes

- **pandas is pinned to `>=2.3,<3`.** `mantis-tsfm` requires `pandas<3.0`, so pandas 3 cannot be installed alongside it. Do not upgrade pandas past 2.x until Mantis supports it.
- **mantis-tsfm** (`>=1.1.0`) provides the Mantis models used in `notebooks/lias_demo_MANTIS.ipynb` and `notebooks/ieee_demo_MANTIS.ipynb`. Pretrained weights download from Hugging Face on first use.
- **momentfm** installs from the MOMENT GitHub repo (see `[tool.uv.sources]` in `pyproject.toml`).
- **torch** comes from PyPI. On Windows that build is CPU-only; on Linux it includes CUDA. To use an NVIDIA GPU on Windows, install a CUDA build of torch into `.venv` (see [pytorch.org](https://pytorch.org/get-started/locally/)). The notebooks run on CPU, just more slowly.

## Datasets

- LIAS: the demo notebooks (`notebooks/lias_demo_*.ipynb`) use windows of 512, 1024 and 2048 samples (0.36, 0.72 and 1.43 s), with 50% overlap, each averaged down to 512 values.
- IEEE broken rotor bar: see [docs/IEEE.md](docs/IEEE.md).

## Saved features

Making the features takes a long time (hours for IEEE), so the demo notebooks save the merged features of every run, the table `rename_and_merge()` returns, as `data/features/<folder>/<feature type>_w<window size>.csv`, e.g. `data/features/LIAS/moment_w1024.csv`. The next time, they load these files instead of making the features again, and only train and test the models. Set `RECOMPUTE = True` at the top of a notebook to make its features again.

The files are read back exactly as they were saved (`common/feature_files.py`). `data/` is not committed, so the first run on each computer makes them.
