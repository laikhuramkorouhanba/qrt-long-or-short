# Asset Allocation Performance Forecasting

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Model](https://img.shields.io/badge/model-CatBoost-orange)
![License](https://img.shields.io/badge/license-MIT-green)

A solution to the **Asset Allocation Performance forecasting** challenge
(ENS Challenge Data #167, hosted by QRT): predict whether each portfolio
allocation will move up or down in the next period, using a 20-day window of its
past returns and signed trading volume.

## The challenge

Each observation is one allocation on one date, described by a 20-day history of
daily returns (`RET_1` ... `RET_20`), signed trading volume
(`SIGNED_VOLUME_1` ... `SIGNED_VOLUME_20`), a median daily turnover, and a
`GROUP` label identifying its allocation family. The task is a binary
classification: will the next-period return be positive or negative? The metric
is accuracy, and because the target is close to balanced, even a small edge over
0.50 is meaningful.

Full challenge description: https://challengedata.ens.fr/challenges/167

## Approach

Each 20-day window is reduced to a compact set of engineered features, and a
single CatBoost classifier is trained on them with `GROUP` passed as a native
categorical.

Features (see [`src/features.py`](src/features.py)):

- **Core statistics** — mean return, return volatility, mean and volatility of
  signed volume.
- **Recency** — an exponentially weighted return (span 10) so recent days weigh
  more.
- **Distribution shape** — skewness and excess kurtosis.
- **Drawdown risk** — maximum drawdown and the ulcer index.
- **Momentum** — the most recent five days minus the earliest five.
- **Consistency** — the win rate (share of positive days).
- **Liquidity** — median daily turnover and an Amihud illiquidity proxy.
- **Flow** — the within-window correlation between returns and signed volume.
- **Group-relative context** — percentile ranks and z-scores of several features
  computed within each `GROUP`.

All features are winsorised at the 1st and 99th percentiles to limit the effect
of extreme spikes.

## Results

| Metric | Score |
| --- | --- |
| 5-fold cross-validation accuracy | **0.5303** (std 0.0021) |
| Public leaderboard | **0.5203** |
| QRT benchmark | 0.5079 |

## Repository structure

```
qrt-asset-allocation-challenge/
├── notebook.ipynb        # end-to-end: load, engineer, cross-validate, predict
├── src/
│   └── features.py       # feature engineering (imported by the notebook)
├── data/
│   └── README.md         # how to download the data (not included here)
├── report/               # compact write-up (see below)
├── requirements.txt
├── LICENSE
└── .gitignore
```

## Reproduce

```bash
# 1. Install dependencies (a virtual environment is recommended)
pip install -r requirements.txt

# 2. Download the data and place it in data/  (see data/README.md)

# 3. Open the notebook and run top to bottom
jupyter notebook notebook.ipynb
```

The notebook reads its file paths and run settings from a single configuration
cell near the top. The reported numbers use CatBoost on GPU (`TASK_TYPE = "GPU"`);
set it to `"CPU"` to run without a GPU, at the cost of small numerical
differences.

## Data

The dataset is **not included** in this repository. It is the property of QRT
and ENS and is available only through the challenge platform after registration.
See [`data/README.md`](data/README.md) for the download link and the filenames
the code expects.

## Report

A compact write-up of the method and results is in [`report/`](report/).

## Attribution

The idea of complementing per-allocation features with a cross-sectional,
group-relative view is adapted from QRT's `benchmark_submission.ipynb` (which
averages performance across allocations sharing a timestamp). That benchmark
notebook is QRT's material and is not redistributed here. The rest of the
feature engineering and modelling is original to this project.

## License

Code is released under the [MIT License](LICENSE). The competition data is not
covered by this license and belongs to QRT and ENS.

## Authors

<!-- Add author names / handles here before publishing. -->
- [AUTHOR 1]
- [AUTHOR 2]
- [AUTHOR 3]
- [AUTHOR 4]
- [AUTHOR 5]
