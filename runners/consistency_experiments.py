"""Reproduce the parametric, nonparametric and warm-start RC convergence curves.

Each experiment writes one convergence.csv under results/consistency.
Use --dry-run for a small run under results/dry_run/consistency.
"""
from dataclasses import dataclass
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingRegressor

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

import fit_cate
import helpers


OUTPUT = ROOT / "results" / "consistency"
SAMPLE_SIZES = (200, 400, 800, 1600, 3200, 6400, 12800, 25600)
START_N = 25600
SUBSET_SIZES = (25, 50, 100, 200, 400, 800, 1600, 3200)
REPLICATIONS = 20
SEED = 12345

RAW_MEAN = dict(n_estimators=40, learning_rate=0.1, max_depth=1, subsample=1., min_samples_leaf=50)
START_MEAN = dict(n_estimators=200, learning_rate=0.05, max_depth=2, subsample=1., min_samples_leaf=20)


@dataclass
class Panel:
    X: np.ndarray
    A: np.ndarray
    Y: np.ndarray
    tau: np.ndarray
    design: helpers.SADDesign


def generate_panel(sample_size, seed, *, warm_start=False):
    """Draw a five-period panel with known effects for measuring prediction error."""
    n = sample_size
    rng = np.random.default_rng(seed)
    cohort_sizes = n * np.array([.1, .2, .2, .2, .2, .1])
    counts = cohort_sizes.astype(int)
    counts[np.argsort(counts - cohort_sizes)[:n - counts.sum()]] += 1
    design = helpers.SADDesign(T=5, counts_by_time=counts)
    x = rng.uniform(-1, 1, size=(n, 1))
    adoption = design.sample_A(rng)
    time = np.arange(5, dtype=float)
    mu0 = 0.55 + 0.1 * time + x * (0.3 - 0.03 * time)
    tau = np.linspace(1.3, 0.7, 5) + x * np.array([0, 0, 0, 0, 0.35])
    if warm_start:
        tau *= np.where(x >= 0, 1., -1.)
    y = mu0 + rng.normal(0, 0.1, size=(n, 5))
    for i, a in enumerate(adoption):
        if a <= design.T:
            y[i, a - 1:] += tau[i, :design.T - a + 1]
    return Panel(x, adoption, y, tau, design)


def nmse(estimate, truth, *, sign_invariant=False):
    """For an unsigned estimate, allow one sign flip per unit's lag vector."""
    squared_error = np.sum((estimate - truth) ** 2, axis=1)
    if sign_invariant:
        squared_error = np.minimum(squared_error, np.sum((estimate + truth) ** 2, axis=1))
    return squared_error.mean() / np.mean(np.sum(truth ** 2, axis=1))


def fit_unsigned(panel, option, seed, mean_params=None, moment_params=None):
    result = fit_cate.fit_rc(
        panel.X, panel.Y, panel.design, option=option, random_state=seed,
        mu_gbrt_params=mean_params, moment_gbrt_params=moment_params,
        ridge_alpha=0, nls_ridge=0, lambda_trace=1. / np.sqrt(len(panel.X)),
        n_starts=5, max_nfev=2000, convex_max_iters=2000,
    )
    return result.tau_pm_hat


def run_unsigned_replication(sample_size, option, seed):
    panel = generate_panel(sample_size, seed)
    if option == "nonparametric":
        estimate = fit_unsigned(panel, option, seed + 30_000, RAW_MEAN, {**RAW_MEAN, "n_estimators": 60})
    else:
        estimate = fit_unsigned(panel, option, seed + 30_000)
    return {"N": sample_size, "nmse": nmse(estimate, panel.tau, sign_invariant=True)}


def rlearner_data(panel, mu_hat, subset):
    """Stack the eligible treated and not-yet-treated rows at each lag and time."""
    units, lags, residuals, treatments = [], [], [], []
    pi = panel.design.pi
    for lag in range(panel.design.T):
        for t in range(1, panel.design.T - lag + 1):
            eligible = (panel.A == t) | (panel.A > t + lag)
            idx = subset[eligible[subset]]
            propensity = pi[t] / (pi[t] + pi[t + lag + 1:].sum())
            units.append(idx)
            lags.append(np.full(len(idx), lag, dtype=int))
            residuals.append(panel.Y[idx, t + lag - 1] - mu_hat[idx, t + lag - 1])
            treatments.append((panel.A[idx] == t).astype(float) - propensity)
    return tuple(np.concatenate(parts) for parts in (units, lags, residuals, treatments))


def weighted_prediction(x, residual, regressor, x_predict, seed):
    model = GradientBoostingRegressor(
        n_estimators=60, learning_rate=0.05, max_depth=1, min_samples_leaf=20, random_state=seed,
    )
    model.fit(x, residual / regressor, sample_weight=regressor**2)
    return model.predict(x_predict)


def compare_signed_estimators(panel, mu_hat, unsigned, subset, seed):
    """Learn one sign across lags, then compare with a direct fit for each lag."""
    unit, lag, residual, treatment = rlearner_data(panel, mu_hat, subset)
    m = len(subset)
    warm_regressor = treatment * unsigned[unit, lag]
    keep = np.abs(warm_regressor) > 1e-8
    sign = np.ones(len(panel.X))
    if keep.any():
        prediction = weighted_prediction(panel.X[unit[keep]], residual[keep], warm_regressor[keep],
                                         panel.X, seed + 100_000 + m)
        sign = np.where(prediction >= 0, 1., -1.)

    direct = np.zeros_like(unsigned)
    for h in range(panel.design.T):
        keep = (lag == h) & (np.abs(treatment) > 1e-8)
        if keep.any():
            direct[:, h] = weighted_prediction(panel.X[unit[keep]], residual[keep], treatment[keep],
                                                panel.X, seed + 200_000 + 10 * m + h)
    return {"warm_start": nmse(unsigned * sign[:, None], panel.tau),
            "direct_from_scratch": nmse(direct, panel.tau)}


def run_warm_start_replication(sample_size, subset_sizes, replication_id):
    """Reveal nested subsets of assignments from the same panel and score both fits."""
    n = sample_size
    seed = SEED + replication_id
    panel = generate_panel(n, seed, warm_start=True)
    unsigned = fit_unsigned(panel, "nonparametric", seed + 30_000,
                            START_MEAN, {**START_MEAN, "n_estimators": 250})
    means = helpers.fit_mu_models(panel.X, panel.Y, option="nonparametric",
                                  random_state=seed + 80_000, gbrt_params=START_MEAN)
    mu_hat = helpers.predict_mu(means, panel.X)
    order = np.random.default_rng(SEED + 100_003 * replication_id + 10_007 * n).permutation(n)

    rows = []
    for m in subset_sizes:
        errors = compare_signed_estimators(panel, mu_hat, unsigned, order[:m], seed + 30_000)
        for method, error in errors.items():
            rows.append({"N": n, "M": m, "method": method, "nmse": error})
    return rows


def write_convergence(rows, keys, output_dir):
    curve = pd.DataFrame(rows).groupby(keys, as_index=False).agg(mean_nmse=("nmse", "mean"))
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "convergence.csv"
    curve.to_csv(path, index=False)
    print(f"Wrote {path}", flush=True)


def run_experiments(output_dir, jobs, sample_sizes=SAMPLE_SIZES, start_size=START_N,
                    subset_sizes=SUBSET_SIZES, replications=REPLICATIONS):
    """Average the unsigned and warm-start prediction errors into three CSVs."""
    with Parallel(n_jobs=jobs) as parallel:
        for option in ("parametric", "nonparametric"):
            rows = parallel(
                delayed(run_unsigned_replication)(sample_size, option, SEED + 1_000_000 * i + replication_id)
                for i, sample_size in enumerate(sample_sizes)
                for replication_id in range(replications)
            )
            write_convergence(rows, ["N"], output_dir / option)
        panels = parallel(
            delayed(run_warm_start_replication)(start_size, subset_sizes, replication_id)
            for replication_id in range(replications)
        )
        write_convergence([row for panel in panels for row in panel], ["N", "M", "method"], output_dir / "start")


def main(argv=None):
    args = helpers.parse_simulation_args(__doc__, OUTPUT, "Fit all three curves on small panels", argv)
    if args.dry_run:
        run_experiments(args.output, args.jobs, sample_sizes=(60, 100), start_size=100,
                        subset_sizes=(25, 50), replications=1)
    else:
        run_experiments(args.output, args.jobs)


if __name__ == "__main__":
    main()
