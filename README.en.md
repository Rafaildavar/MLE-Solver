# MLE Solver

**[Русский](README.md)**　·　[Research log](research/)　·　[Source history](research/HISTORY.md)　·　[Experiments](research/v5.1/changes.csv)　·　[Reproduction guide](reproduce/)

MLE Solver turns one selected research proposal into a measured experiment. It implements a method and a control, runs trials within a budget, selects a candidate on development data and prepares evidence for review. The declared comparison stays visible even when another candidate wins.

[![The number of complete comparisons rose from 56 to 74 out of 80, with 12 additional M4 program comparisons and 6 additional search comparisons.](docs/coverage-en.svg)](research/v5.1/)

**What improved?** With the same 80 eligible cards, v5.1 completed 18 additional comparisons. Sixteen repeated an existing pair under different execution conditions. After [grouping duplicates](research/v5.1/distinct-pairs.csv), the number of distinct comparisons rose from **42 to 44**. The proposed method lost to the control in both new pairs.

## Why keep two results?

On [M4 Hourly](research/v5.1/m4/), the proposed method adjusted yesterday’s forecast profile using the most recent six hours. The solver also tried a smaller adjustment. The same 207 held-out series were scored for all three programs. Lower OWA is better.

| Program | Role | Development OWA | Holdout OWA |
|---|---|---:|---:|
| [Full adjustment](research/v5.1/m4/2.py) | Proposed method | 0.704814 | 0.745566 |
| [No adjustment](research/v5.1/m4/3.py) | Control | 0.644475 | 0.631458 |
| [10% adjustment](research/v5.1/m4/4.py) | Selected on development data | **0.642391** | **0.631007** |

The full adjustment increased holdout error by **0.114108**. The selected candidate scored slightly better than the control. Reporting only the winner would have missed the negative result.

## v4.1 vs v5.1

| Measurement | v4.1 | v5.1 |
|---|---:|---:|
| [Completed runs on valid inputs](research/v5.1/primary-runs.csv) | 375 / 383 | 383 / 383 |
| [Cards with both holdout scores](research/v5.1/card-results.csv) | 56 / 80 | 74 / 80 |
| [Invalid partitions rejected before training](research/v5.1/recheck.csv) | 0 / 5 | 5 / 5 |
| [Sequential time before external scoring](research/v5.1/balanced-paired.csv) | 686.71 s | 694.13 s |

* **Within cards**, v5.1 recorded 35 method wins, 38 losses and one tie. A third candidate was selected on 22 of those 74 cards. Six comparisons were incomplete, with two missing method scores and four missing control scores.
* **Across versions**, the selected solution improved on 216 of the [375 common valid cases](research/v5.1/paired.csv), tied on 147 and regressed on 12. Eight recovered runs lacked a baseline score. The study used recorded or scripted planner outputs. See [replay conditions](research/v5.1/replay-slices.csv) for differences in the actual requests and responses.
* **Transfer remains uncertain.** Synthetic tasks account for 126 of the 216 improvements. No source met the predeclared gain threshold across [seven additional real-world tasks](research/v5.1/field-paired.csv). Three time series tasks regressed.

## Reproduce locally

```bash
git clone https://github.com/Rafaildavar/MLE-Solver.git
cd MLE-Solver
python3 verify.py
```

The verifier uses the Python 3.10+ standard library. To regenerate the data, fit the models and score the [E1-rmse example](research/v5.1/example/) without an API key, run the following in a POSIX shell.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python reproduce/offline.py
```

Expected output includes `Matched 1/1 archived outcomes`. The method reduces RMSE from 1.719239 to 1.157079 while the selected sparse polynomial achieves 1.052069. Each run writes to a new directory under `harness/runs/`.

```bash
python -m pip install -r reproduce/requirements.txt
python -m pytest -q solver
python reproduce/offline.py --suite all --compare --strict
```

The full command needs Git history for v4.1. The [publication check](research/v5.1/recheck.csv) matched 278 outcomes on 139 generated inputs, including five expected rejections. Strict mode also checks the exact prediction bytes. Results may differ across numerical libraries or platforms. The original environment was CPython 3.10.14 on macOS arm64.

## Explore the archive

[Solver interface](solver/) · [Example cards](solver/examples/) · [5,521 runs, including repeats](research/v5.1/all-episodes.csv) · [Full study in Russian](research/v5.1/RESULTS.md)

Open [`research/v5.1/index.html`](research/v5.1/index.html) locally to browse [160 cards](research/v5.1/index-pairs.csv) and [627 version comparisons](research/v5.1/index-versions.csv) across all series. Historical commits were imported from [18 saved source snapshots](research/HISTORY.md). Experiment dates and import dates are recorded separately.

The public replay covers synthetic tabular cases. Search, learning curves and code experiments require the original external evaluation process. Competition data, private conversations and credentials are excluded.
