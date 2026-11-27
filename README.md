# Fit CATE Once: Model-Assisted Randomization Tests Without Sample Splitting

Hi! This is the repository for replicating the experiments in our paper -- [Fit CATE Once: Model-Assisted Randomization Tests Without Sample Splitting](https://arxiv.org/abs/2605.09116). We propose to estimate an unsigned version of the conditional average treatment effect (CATE) from the covariance structure of residualized outcomes in panel experiments, while leaving the realized assignments for randomization inference.

## 1. Overview

There are four experiments in our paper, see the table below.

Except for the consistency and warm-start experiment, we compare four randomization tests (RTs): RT(CATE) uses our proposed CATE estimator, RT(CA) uses covariate adjustment, RT(DM) uses a difference in means, and RT(SS) uses sample splitting.

| Experiment | What it measures | In the paper |
| --- | --- | --- |
| Size and power under staggered adoption | Type I error and power of the four tests when treatment effects are constant across lags or vary with lag | Figures 1 and 2 |
| Consistency and warm-start | How estimation error changes with sample size and whether the unsigned estimate helps recover signed effects when few assignments are available | Figures 3 and 5 |
| Chicago procedural-justice training program | How the four tests compare across officer subgroups and training cohorts | Tables 1 and 2 |
| Size and power in additional designs | Type I error and power in parallel-group, two-period crossover, and repeated crossover trials | Figure 4 |

## 2. Repository layout

```text
.
├── data/                # to store the Chicago datasets
├── figures/             # generated paper figures
├── results/             # generated experiment outputs
├── runners/             # experiment runners
├── fit_cate.py          # Our proposed unsigned CATE estimator
├── helpers.py           # Shared utilities
├── plot_figures.py      # (re)draw the figures from CSV outputs
├── run_replication.py   # runs the full-scale replication
├── requirements.txt     # Python package versions used for replication
└── README.md
```

## 3. Preparation

### 3.1. Create a Python environment

We implemented the experiments with Python 3.12.3. It is recommended to create a virtual environment from the repository root to replicate our results.

**Windows Command Prompt**

```bat
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
```

**macOS or Linux**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
```

### 3.2. Install the dependencies

With the environment active, install the pinned packages and check that the estimator and plotting script import successfully.

```console
python -m pip install -r requirements.txt
python -c "import fit_cate, helpers, plot_figures"
```

### 3.3. (Optional) Download the Chicago data

Our real-data experiment requires the Chicago procedural-justice training program dataset to be placed under `data/`, which we do not redistribute in this repository. Here are the steps to download the datasets:


1. **Officer panel.** Save `pj_officer_level_balanced.rda` directly in `data/`. This file from the `staggered` R package contains the monthly outcomes from January 2011 through December 2016 and the exact training dates. [[Link]](https://raw.githubusercontent.com/jonathandroth/staggered/921f265848a13ae169a4208fc05c0bcf524b9806/data/pj_officer_level_balanced.rda)
2. **Officer and incident records.** Save and extract the ZIP, rename the extracted folder `procedural_justice_revisited-master`, and place it inside `data/`. This reanalysis data supplies race, gender, birth year and appointment year, together with pretreatment outcomes. [[Link]](https://github.com/george-wood/procedural_justice_revisited/archive/935f57400e6433ad1759c2b3b5d15f0e769370c2.zip)

The runner needs these six files at the paths shown.

```text
data/
├── pj_officer_level_balanced.rda
└── procedural_justice_revisited-master/
    └── data/
        ├── officers/
        │   └── officers.csv
        ├── complaints/
        │   ├── complaints_2000_2016.csv
        │   └── accused_2000_2016.csv
        └── force/
            ├── trr_main_2004_2016.csv
            └── trr_officers_2004_2016.csv
```

## 4. Run the experiments

We prepared a comprehensive runner `run_replication.py`, running it automatically runs all four experiments introduced above. By default, all the results are generated conditional on the random seed `12345`. We recommend starting with a dry run to check the installation and both data downloads.

```console
python run_replication.py --dry-run
python plot_figures.py --dry-run --results-dir results/dry_run
```

The first command runs all four experiments at a smaller scale and writes 17 CSVs under `results/dry_run/`. The second command draws the first simulation panel under `dry_run/figures/`.

For a full replication, use the following command.

```console
python run_replication.py
```

This command overwrites the 17 experiment CSVs under `results/`. It takes roughly 150 minutes for the full run on a Windows machine with an Intel Core i9-14900HX and eight workers, we call it the default machine.

If you have more computational resources, use `--jobs 24`, for example, to run the simulations with 24 workers. To write the full results to a separate directory, use `python run_replication.py --output my_results`.

In addition, it is possible to replicate one experiment at a time as well.

### 4.1. Size and power experiment under staggered adoption design

```console
python -m runners.simulated_experiments
```

This experiment estimates rejection rates for the four tests under lag-invariant and lag-varying effects. RT(CATE) has the highest empirical power in all 20 comparisons shown in Figures 1 and 2. The runner writes seven size and power tables under `results/simulated/` and takes about 70 minutes using the default machine.

### 4.2. Consistency and warm-start experiment

```console
python -m runners.consistency_experiments
```

This experiment measures prediction error for the parametric and nonparametric unsigned estimators as sample size increases. In the warm-start comparison, both estimators see the same subset of treatment assignments. One uses them to learn the sign of the unsigned estimate, and the other fits the signed effects directly. The warm start gives lower prediction error when few assignments are available. The runner writes three `convergence.csv` files under `results/consistency/` and takes about 35 minutes using the default machine.

### 4.3. Real-data experiment with Chicago procedural-justice training program

```console
python -m runners.real_experiments
```

For each of three outcomes (complaints, sustained or settled complaints, and use-of-force reports), we test five race/ethnicity subgroup hypotheses and six cohort hypotheses about the effect one quarter after training. The runner writes all 33 comparisons to `results/real/Chicago.csv`. In most of the hypotheses, RT(CATE) gives the smallest $p$-values, it also rejects hypotheses which the baselines do not. The run takes about one minute.

### 4.4. Size and power in parallel-group and crossover trials

```console
python -m runners.design_experiments
```

The runner writes `size.csv` and `power.csv` for each design under `results/designs/`. The run takes about 30 minutes using the default machine.

Each of the four individual commands also accepts `--dry-run`. For example, `python -m runners.real_experiments --dry-run` writes the two Chicago comparisons to `results/dry_run/real/Chicago.csv`.

## 5. Results and figures

### 5.1. Locate the results

Before or after a replication, `results/` contains the following tables.

```text
results/
├── simulated/
│   ├── static/
│   │   ├── global/             size.csv, power.csv
│   │   └── subgroups/          power.csv
│   └── lagged/
│       ├── lags/               size.csv, power.csv
│       └── time-lags/          size.csv, power.csv
├── consistency/
│   ├── parametric/             convergence.csv
│   ├── nonparametric/          convergence.csv
│   └── start/                  convergence.csv
├── real/                       Chicago.csv
└── designs/
    ├── parallel/               size.csv, power.csv
    ├── two_period_crossover/   size.csv, power.csv
    └── repeated_crossover/     size.csv, power.csv
```

### 5.2. Draw the figures

```console
python plot_figures.py
```

This command reads the CSVs in `results/` and writes 22 PDF panels to `figures/`. If you used a different results directory, run `python plot_figures.py --results-dir my_results --output my_figures`.

| PDF filename prefixes in `figures/` | Corresponding display in the revised manuscript |
| --- | --- |
| `fig1_` through `fig3_` | Figure 1, lag-invariant effects |
| `fig4_` through `fig7_` | Figure 2, lag-varying effects |
| `fig8_` and `fig9_` | Figure 3, nonparametric estimation and warm starts |
| `fig10_` through `fig15_` | Additional visualizations of the Chicago results in Tables 1 and 2 |
| `fig16_` through `fig21_` | Figure 4, parallel-group and crossover trials |
| `fig22_` | Figure 5, parametric estimation |

## 6. Citation

Thank you for your interest in our method! If you use it or find it helpful, kindly cite our paper :)

```bibtex
@misc{zheng2026fitcateoncemodelassisted,
  title         = {Fit {CATE} Once: Model-Assisted Randomization Tests Without Sample Splitting},
  author        = {Fangnan Zheng and Yao Zhang},
  year          = {2026},
  eprint        = {2605.09116},
  archivePrefix = {arXiv},
  primaryClass  = {stat.ME},
  url           = {https://arxiv.org/abs/2605.09116}
}
```
