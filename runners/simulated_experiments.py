"""Reproduce the staggered-adoption size and power tables for Figures 1–7 in our paper.

Run with no arguments to write seven CSVs in results/simulated. Use --dry-run
for two replications and 99 randomization draws per cell in results/dry_run/simulated.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import os
from pathlib import Path
import sys
import zlib

# The parallel jobs are independent replications. Use one BLAS thread per job.
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

import helpers
import fit_cate

OUTPUT = ROOT / 'results' / 'simulated'
SAMPLE_SIZES = (100, 200, 300, 400, 500)
PERIODS = 5
REPLICATIONS = 1000
PERMUTATIONS = 1000
SEED = 12345
ALPHA = 0.1
# These first replication IDs select the random streams used for the published tables.
REP_START = {'static': 91000, 'lagged': 80000}
GBRT = dict(n_estimators=80, learning_rate=.05, max_depth=1, subsample=1., min_samples_leaf=10)


def schedule():
    """Five sample sizes under each setting, plus four lag-specific nulls at N=300."""
    cells = [
        dict(mode=mode, N=n, setting=setting, null_lag=0)
        for mode in ('static', 'lagged')
        for setting in ('power', 'validity')
        for n in SAMPLE_SIZES
    ]
    cells.extend(dict(mode='lagged', N=300, setting='validity', null_lag=lag)
                 for lag in range(1, PERIODS))
    return cells


def generate_panel(cell, rng):
    """Draw covariates, cohort assignments and observed outcomes for one panel."""
    n = cell['N']
    static = cell['mode'] == 'static'
    if static:
        z = rng.uniform(-1, 1, size=n)
        u = rng.choice((-1., 1.), size=n)
        sign = rng.choice((-1., 1.), size=n, p=(.47, .53))
        X = np.column_stack((z, u, u * sign))
    else:
        u = rng.choice((-1., 1.), size=n, p=(.425, .575))
        sign = rng.choice((-1., 1.), size=n, p=(.425, .575))
        X = np.column_stack((u, u * sign))

    counts = [(n // 20) * c for c in (2, 3, 3, 3, 3, 6)]
    design = helpers.SADDesign(PERIODS, counts)
    A = design.sample_A(rng)
    lag = np.arange(PERIODS)
    mu0 = (-.3 * X[:, 0] + .2 * X[:, 1])[:, None] * (.7 + .1 * np.arange(1, PERIODS + 1))
    if static:
        effect = ((.80 + .04 * z + .09 * np.maximum(z, 0)**2) * X[:, 1] * X[:, 2]
                  + .25 * u + .04 * z)
        tau = np.repeat(effect[:, None], PERIODS, axis=1)
        if cell['setting'] == 'validity':
            tau.fill(0.)
        covariance = (-.8)**np.abs(lag[:, None] - lag)
    else:
        tau = (.5 + lag * (lag + 1) / 40) * (X[:, 0, None] * X[:, 1, None]
                                              + 3 * lag * X[:, 0, None] / 40)
        if cell['setting'] == 'validity':
            tau[:, cell['null_lag']] = 0.
        covariance = .6**2 * np.eye(PERIODS)
    Y = mu0 + rng.multivariate_normal(np.zeros(PERIODS), covariance, size=n)
    for i, adoption in enumerate(A):
        if adoption <= PERIODS:
            Y[i, adoption - 1:] += tau[i, :PERIODS - adoption + 1]
    return X, A, Y, design


def candidate_scores(components):
    """Tabulate each unit's oriented LR score for every candidate adoption time."""
    design = components.design
    assignments = np.broadcast_to(np.arange(1, design.T + 2)[:, None], (design.T + 1, design.N))
    tau = helpers.orient_cate_for_assignments(
        design, components.residuals, components.tau_pm_hat, assignments)[0]
    mu0 = helpers.untreated_mean_from_tau(design, components.mu_hat, tau)
    scores = []
    for lag in range(design.T):
        by_cohort = []
        for t in range(1, design.T - lag + 1):
            time = t + lag - 1
            residual = components.Y[None, :, time] - mu0[..., time]
            by_cohort.append(2 * tau[..., lag] * residual - tau[..., lag]**2)
        scores.append(by_cohort)
    return scores


def global_rv_statistics(bank, scores, subset):
    """Average cohort scores within lag, giving each lag equal weight."""
    selected = bank if subset is None else bank[:, subset]
    indices = bank.astype(int) - 1
    units = np.arange(bank.shape[1])
    by_lag = []
    for tables in scores:
        by_cohort = []
        for t, table in enumerate(tables, 1):
            terms = table[indices, units]
            if subset is not None:
                terms = terms[:, subset]
            by_cohort.append(((selected == t) * terms).mean(axis=1))
        by_lag.append(np.mean(by_cohort, axis=0))
    return np.mean(by_lag, axis=0)


def static_tests(X, A, Y, design, cell, rng, seed, replication_id, n_permutations):
    """Fit once per panel and rank each global or subgroup statistic."""
    rv = fit_cate.fit_rv(X, Y, design, option='nonparametric', mu_option='parametric',
                         mu_degree=2, ridge_alpha=.001, moment_gbrt_params=GBRT)
    mu = helpers.fit_mu_models(X, Y, option='nonparametric', gbrt_params=GBRT)
    mu_hat = helpers.predict_mu(mu, X)
    residuals = Y - mu_hat
    ss = helpers.fit_ss_split(X, Y, A, design, option='nonparametric',
                              split_seed=seed + replication_id + 50_000, mu_models=mu,
                              mu_hat=mu_hat, gbrt_params=GBRT)
    tau = helpers.orient_cate_for_assignments(design, rv.residuals, rv.tau_pm_hat, A)[0]
    components = helpers.build_likelihood_score_components(
        design, X, Y, rv.mu_models, tau, tau_pm_hat=rv.tau_pm_hat)
    scores = candidate_scores(components)
    targets = {None: None}
    if cell['setting'] == 'power' and design.N == 300:
        targets.update(helpers.make_subgroups_by_quantiles(X, K=5))
    for subgroup, subset in targets.items():
        bank = helpers.permute_assignments(A, subset, rng, n_permutations)
        ss_bank = helpers.ss_permutations(ss, A, rng, n_permutations, subgroup=subset)
        target = ('global',) if subset is None else ('subgroups', subgroup)
        tests = [
            ('RV', helpers.likelihood_score_stat_global_from_A(A, components, subset),
             global_rv_statistics(bank, scores, subset)),
            ('DM', helpers.dm_observed_global(A, Y, design, subset),
             helpers.dm_stats_global_from_perms(bank, Y, design.T, subset)),
            ('CA', helpers.ca_observed_global(A, residuals, design, subset),
             helpers.dm_stats_global_from_perms(bank, residuals, design.T, subset)),
            ('SS', helpers.ss_global_statistic(ss, A, subgroup=subset),
             helpers.ss_global_statistic(ss, ss_bank, subgroup=subset)),
        ]
        for method, observed, simulated in tests:
            pvalue = helpers.randomization_pvalue(observed, simulated, relative_tolerance=0.)
            yield target, method, pvalue


def named_seed(seed, replication_id, *tags):
    state = np.random.SeedSequence([seed, replication_id, *tags]).generate_state(1)
    return int(state[0]) % (2**31 - 1)


@dataclass
class RiskSet:
    """Indices of eligible test units and the number k assigned to cohort t."""
    indices: np.ndarray
    k: int
    t: int
    lag: int


def rc_training_support(counts, lag):
    """Structural support rule used for the five-period simulations."""
    occupied = np.flatnonzero(counts)
    return len(occupied) >= 2 and occupied[0] < 2 and lag <= PERIODS - 1 - occupied[0]


class ConditionalTests:
    """One replication's conditional fits and randomization draws.

    All lag-zero comparisons exclude the same 20% auxiliary sample H.
    SS trains on a fixed 50% sample S containing H. At a positive lag,
    RC uses the risk-set complement J when it identifies the target and
    otherwise trains on H and excludes H from the test.
    """

    def __init__(self, X, A, Y, seed, replication_id):
        self.X, self.A, self.Y = X, A, Y
        self.seed, self.replication_id = seed, replication_id
        rng = np.random.default_rng(named_seed(seed, replication_id, 101))
        order = rng.permutation(len(A))
        self.H = np.sort(order[:int(.2 * len(A))])
        self.S = np.sort(order[:int(.5 * len(A))])
        self.bundles = {}
        self.predictions = {}
        self.means = {}
        self.banks = {}

    def counts(self, indices):
        return np.bincount(self.A[indices], minlength=PERIODS + 2)[1:PERIODS + 2]

    def seed_for(self, tag, indices, *more):
        """Use a reproducible stream for each fitting or randomization sample."""
        fingerprint = zlib.crc32(np.asarray(indices, dtype='<i8').tobytes())
        return named_seed(self.seed, self.replication_id, tag, fingerprint, *more)

    def predict_effect(self, method, train, idx):
        # Only training trajectories enter the fit. Prediction takes X alone.
        key = (tuple(train), method)
        ss = method == 'SS'
        if key not in self.bundles:
            X, Y = self.X[train], self.Y[train]
            design = helpers.SADDesign(PERIODS, self.counts(train).tolist())
            means = [helpers.fit_stable_mean(X, Y[:, t]) for t in range(PERIODS)]
            residuals = Y - helpers.predict_mu(means, X)
            seed = self.seed_for(202 if ss else 201, train)
            if ss:
                fit = helpers.fit_conditional_ss(
                    X, residuals, self.A[train], design, seed=seed, gbrt_params=GBRT,
                )
            else:
                fit = fit_cate.fit_conditional_rc(X, residuals, design, seed=seed, gbrt_params=GBRT)
            self.bundles[key] = fit
        bundle = self.bundles[key]
        supported = bundle.supported_lags if ss else None
        # Reuse predictions from the same fit when the requested units form a subset.
        for cached_idx, prediction in self.predictions.get(key, []):
            positions = np.searchsorted(cached_idx, idx)
            if (np.all(positions < len(cached_idx)) and np.array_equal(cached_idx[positions], idx)):
                return prediction[positions], supported
        prediction = bundle.predict(self.X[idx])
        self.predictions.setdefault(key, []).append((idx, prediction))
        return prediction, supported

    def target_mean(self, risk, method):
        """Fit CA means on the full panel and RC/SS means on the scoring units."""
        time = risk.t + risk.lag - 1
        idx = risk.indices
        ca = method == 'CA'
        key = (None if ca else tuple(idx), time)
        if key not in self.means:
            if ca:
                model = helpers.make_regressor(option='nonparametric', random_state=12345 + time,
                                               gbrt_params=GBRT)
                model.fit(self.X, self.Y[:, time])
                prediction = model.predict(self.X)
            else:
                model = helpers.fit_stable_mean(self.X[idx], self.Y[idx, time])
                prediction = model.predict(self.X[idx])
            if not np.isfinite(prediction).all():
                raise ValueError('Nonfinite target mean')
            self.means[key] = prediction
        return self.means[key][idx] if ca else self.means[key]

    def labels(self, risk, n_permutations):
        idx, k, t, lag = risk.indices, risk.k, risk.t, risk.lag
        key = (t, lag, tuple(idx), k, n_permutations)
        if key not in self.banks:
            rng = np.random.default_rng(self.seed_for(401, idx, t, lag))
            bank = np.zeros((n_permutations, len(idx)), dtype=bool)
            for row in bank:
                row[rng.choice(len(idx), size=k, replace=False)] = True
            self.banks[key] = np.vstack([self.A[idx] == t, bank]).astype(float)
        return self.banks[key]

    def pvalue(self, method, risk, train, n_permutations):
        idx, k = risk.indices, risk.k
        if k == 0 or k == len(idx):
            return 1.
        if method == 'RC' and not rc_training_support(self.counts(train), risk.lag):
            return 1.
        Y = self.Y[idx, risk.t + risk.lag - 1]
        try:
            if method == 'DM':
                values = Y
            else:
                if len(idx) < 3:
                    return 1.
                values = Y - self.target_mean(risk, method)
            if method in ('RC', 'SS'):
                if len(train) < 3:
                    return 1.
                prediction, supported = self.predict_effect(method, train, idx)
                if method == 'SS' and not supported[risk.lag]:
                    return 1.
                effect = prediction[:, risk.lag]
                if method == 'RC':
                    # The target-only sign is chosen separately for each label.
                    # Taking absolute values gives the corresponding LR contrast.
                    effect, values = np.abs(effect), np.abs(values)
                e = k / len(idx)
                values = 2 * effect * values + (2 * e - 1) * effect**2
            labels = self.labels(risk, n_permutations)
            # Include the observed labels in the same matrix operation as every draw.
            if method in ('DM', 'CA'):
                scores = (labels @ values) / k - ((1 - labels) @ values) / (len(idx) - k)
            else:
                scores = labels @ values
            return helpers.randomization_pvalue(scores[0], scores[1:], relative_tolerance=0.)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            # As in the published runs, an unavailable comparison contributes p=1.
            return 1.

    def evaluate(self, t, lag, n_permutations):
        """Choose the fitting and testing units for each of the four methods."""
        mask = (self.A == t) | (self.A > t + lag)
        eligible = np.flatnonzero(mask)
        complement = np.flatnonzero(~mask)
        base = np.setdiff1d(eligible, self.H) if lag == 0 else eligible
        rc_train, rc_eval = complement, base
        if not rc_training_support(self.counts(complement), lag):
            rc_train, rc_eval = self.H, np.setdiff1d(eligible, self.H)
        samples = [('RC', rc_eval, rc_train), ('DM', base, None), ('CA', base, None),
                   ('SS', np.setdiff1d(eligible, self.S), self.S)]
        for method, idx, train in samples:
            risk = RiskSet(idx, int(np.count_nonzero(self.A[idx] == t)), t, lag)
            yield method, self.pvalue(method, risk, train, n_permutations)


def conditional_targets(cell):
    if cell['null_lag']:
        return [(1, cell['null_lag'])]
    targets = [(t, 0) for t in range(1, PERIODS + 1)]
    if cell['setting'] == 'power' and cell['N'] == 300:
        targets.extend((1, lag) for lag in range(1, PERIODS))
    return targets


def lagged_tests(X, A, Y, cell, seed, replication_id, n_permutations):
    from scipy.special import gammaincc

    tests = ConditionalTests(X, A, Y, seed, replication_id)
    lag_zero = defaultdict(list)
    for t, lag in conditional_targets(cell):
        for method, p in tests.evaluate(t, lag, n_permutations):
            if lag == 0:
                lag_zero[method].append(p)
            if t == 1 and cell['N'] == 300:
                yield ('time-lags', t, lag), method, p
    for method, values in lag_zero.items():
        if len(values) != PERIODS:
            raise ValueError('Fisher combination requires all five cohort p-values')
        yield ('lags', 0), method, float(gammaincc(PERIODS, -np.log(values).sum()))


def run_replication(cell, replication_id, seed, n_permutations):
    rng = np.random.default_rng(seed + replication_id)
    X, A, Y, design = generate_panel(cell, rng)
    if cell['mode'] == 'static':
        return list(static_tests(X, A, Y, design, cell, rng, seed, replication_id, n_permutations))
    return list(lagged_tests(X, A, Y, cell, seed, replication_id, n_permutations))


TARGET_COLUMNS = {'global': (), 'subgroups': ('subgroup',), 'time-lags': ('t', 'lag'), 'lags': ('lag',)}


def summarize_cell(cell, results, replications, permutations):
    counts = defaultdict(int)
    for trial in results:
        for target, method, pvalue in trial:
            counts[target, method] += int(pvalue <= ALPHA)

    kind = 'power' if cell['setting'] == 'power' else 'size'
    for (target, method), count in counts.items():
        name, *coordinates = target
        path = Path(cell['mode'], name, f'{kind}.csv')
        rate = count / replications
        mcse = np.sqrt(rate * (1 - rate) / (replications - 1)) if replications > 1 else np.nan
        yield path, {
            'N': cell['N'], **dict(zip(TARGET_COLUMNS[name], coordinates)), 'method': method,
            'rejections': count, 'replications': replications, 'permutations': permutations,
            'seed': SEED, 'rate': rate, 'mcse': mcse, 'lower': rate - 2 * mcse, 'upper': rate + 2 * mcse,
        }


def run_experiments(output_dir, jobs, replications=REPLICATIONS, n_permutations=PERMUTATIONS):
    """Simulate each cell, aggregate its rejection rates and write the seven tables."""
    tables = defaultdict(list)
    cells = schedule()
    with Parallel(n_jobs=jobs) as parallel:
        for i, cell in enumerate(cells, start=1):
            first = REP_START[cell['mode']]
            trials = parallel(delayed(run_replication)(cell, replication_id, SEED, n_permutations)
                              for replication_id in range(first, first + replications))
            for path, row in summarize_cell(cell, trials, replications, n_permutations):
                tables[path].append(row)
            print(f'Completed {i}/{len(cells)} simulation cells', flush=True)

    for path, rows in tables.items():
        keys = ['N', *TARGET_COLUMNS[path.parent.name], 'method']
        table = pd.DataFrame(rows).sort_values(keys)
        destination = output_dir / path
        destination.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(destination, index=False)
        print(f'Wrote {destination}', flush=True)


def main(argv=None):
    args = helpers.parse_simulation_args(
        __doc__, OUTPUT, "Run two replications and 99 draws per cell", argv,
    )
    if args.dry_run:
        run_experiments(args.output, args.jobs, replications=2, n_permutations=99)
    else:
        run_experiments(args.output, args.jobs)


if __name__ == '__main__':
    main()
