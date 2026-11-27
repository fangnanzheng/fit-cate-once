"""Simulate the three appendix designs and write six size and power tables for Figures 16–21.

Use --dry-run for two panels per cell in results/dry_run/designs.
"""
import hashlib
import os
from itertools import product
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if not __package__:
    sys.path.insert(0, str(ROOT))

# Keep the published single-threaded linear algebra in each replication.
for variable in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '1'

import numpy as np
import pandas as pd
from joblib import Parallel, delayed, parallel_config
from scipy.linalg import cho_factor, cho_solve, null_space
from scipy.optimize import nnls
from sklearn.ensemble import GradientBoostingRegressor

import helpers


OUTPUT = ROOT / 'results' / 'designs'
REPLICATIONS = 3000
PERMUTATIONS = 1000
SAMPLE_SIZES = (100, 200, 300, 400, 500)
METHODS = ('CATE', 'CA', 'DM', 'SS')
ALPHA = .10
SEED = 12345
OUTPUT_NAMES = {'parallel': 'parallel', 'two_period_4plus2': 'two_period_crossover',
                'repeated': 'repeated_crossover'}
# First replication ID for each published design and setting.
REP_START = {
    'parallel': {'size': 1790000, 'power': 1780000},
    'two_period_4plus2': {'size': 1890000, 'power': 2400000},
    'repeated': {'size': 1450000, 'power': 2700000},
}
SS_DEPTH = {
    'parallel': (1, 1, 1, 2, 2),
    'two_period_4plus2': (1, 1, 2, 2, 2),
    'repeated': (1, 2, 2, 2, 2),
}
PARALLEL_SCALE = .325
REPEATED_MEAN = .70 * .28 * .08 / np.sqrt(1 + .08**2)
REPEATED_INTERACTION = .222
# The kappa column reports the root mean square of the on-treatment effect.
EFFECT_RMS = {
    'parallel': PARALLEL_SCALE,
    'two_period_4plus2': np.hypot(.045, .39),
    'repeated': np.sqrt(REPEATED_MEAN**2 + .1045**2 + REPEATED_INTERACTION**2),
}

IDENTITY = np.eye(6)
VISIT_GAPS = np.abs(np.arange(6)[:, None] - np.arange(6)[None, :])
ERROR_CHOLESKY = np.linalg.cholesky(.6**2 * .4**VISIT_GAPS)
AR_COVARIANCES = tuple(rho**VISIT_GAPS for rho in np.linspace(0., .85, 18))
RANDOM_INTERCEPT = np.ones((6, 6))
ADJACENT = (np.arange(5), np.arange(1, 6))
TRIANGLE = np.triu_indices(3)
DIRECTION = np.array([1., 1., 1., 1., -1., -1.])
DIRECTION_NORM = np.linalg.norm(DIRECTION)
CYCLE_START = np.arange(0, 6, 2)
TRANSFORMS = {
    'two_period_4plus2': np.vstack((null_space(DIRECTION[None, :]).T, DIRECTION / DIRECTION_NORM)),
    'repeated': np.vstack(((IDENTITY[CYCLE_START] + IDENTITY[CYCLE_START + 1]) / 2,
                          (IDENTITY[CYCLE_START] - IDENTITY[CYCLE_START + 1]) / 2)),
}
ADJUSTMENT_ROWS = {'two_period_4plus2': 5, 'repeated': 3}


def noise_basis(transform, first_treatment_row):
    """Use projected noise moments outside the treatment-contaminated diagonal."""
    entries = np.triu(np.ones((6, 6), dtype=bool))
    diagonal = np.arange(first_treatment_row, 6)
    entries[diagonal, diagonal] = False
    intercept = (transform @ RANDOM_INTERCEPT @ transform.T)[entries]
    bases = tuple(np.column_stack((intercept, (transform @ ar @ transform.T)[entries]))
                  for ar in AR_COVARIANCES)
    return entries, bases


NOISE_BASES = {name: noise_basis(transform, ADJUSTMENT_ROWS[name])
               for name, transform in TRANSFORMS.items()}


def assignment_design(name, sample_size):
    """List treatment paths and assign the published AB fraction per cycle."""
    if name == 'parallel':
        paths = np.array([[0, 0, 0, 0, 0, 0], [0, 0, 1, 1, 1, 1]])
        bits = np.array([[0], [1]])
        q = .4
    elif name == 'two_period_4plus2':
        paths = np.array([[0, 0, 0, 0, 1, 1], [1, 1, 1, 1, 0, 0]])
        bits = np.array([[0], [1]])
        q = max(18, round(.08 * sample_size)) / sample_size
    elif name == 'repeated':
        bits = np.array(list(product((0, 1), repeat=3)))
        paths = np.stack((bits, 1 - bits), axis=2).reshape(8, 6)
        q = round(.10 * sample_size) / sample_size
    else:
        raise ValueError(f'Unknown design: {name}')
    probabilities = np.prod(np.where(bits, q, 1 - q), axis=1)
    return helpers.SequenceDesign(name, paths, bits, q, probabilities @ paths)


def treatment_effect(name, x):
    """Alternative CATE at all treated visits, with no carryover."""
    if name == 'parallel':
        magnitude = .15 + ((x[:, 0] + 1) / 2 > 1 - .35)
        interaction = magnitude * x[:, 1] * x[:, 2] / np.sqrt(.0225 + 1.3 * .35)
        return PARALLEL_SCALE * ((.20 + interaction) / np.sqrt(1 + .20**2))

    interaction = (.15 + ((x[:, 0] + 1) / 2 > .8)) * x[:, 1] * x[:, 2]
    normalized = interaction / np.sqrt(.0225 + 1.3 * .20)
    if name == 'two_period_4plus2':
        return .045 + .39 * (.40 * x[:, 1] + np.sqrt(1 - .40**2) * normalized)
    # Preserve the arithmetic of the frozen run, including its rounded increment.
    remainder = np.sqrt(1 - .55**2)
    baseline = REPEATED_MEAN + .19 * (.55 * x[:, 1] + remainder * normalized)
    increment = round(REPEATED_INTERACTION - .19 * remainder, 12)
    return baseline + increment * (interaction / np.sqrt(.2825))


def generate_panel(name, sample_size, setting, replication_id):
    """Generate a six-visit panel under the null or the design's alternative."""
    n = sample_size
    design = assignment_design(name, n)
    # Independent streams for panel data, assignment, full bank, split, SS bank, and trees.
    key = hashlib.sha256(f'production|magnitude|{name}'.encode()).digest()
    entropy = [SEED, *np.frombuffer(key[:16], dtype='<u4').tolist(), n, replication_id]
    rngs = [np.random.default_rng(child) for child in np.random.SeedSequence(entropy).spawn(6)]
    data_rng, assignment_rng = rngs[:2]
    x = data_rng.uniform(-1, 1, size=(n, 5))
    x[:, [1, 2]] = data_rng.choice([-1., 1.], size=(n, 2))
    baseline = x @ np.array([.6, -.3, .2, .4, -.2])
    mean = baseline[:, None] * (.7 + .1 * np.arange(1, 7))
    observed = helpers.sample_sequence_assignments(design, n, 1, assignment_rng)[0]
    error = data_rng.normal(size=(n, 6)) @ ERROR_CHOLESKY.T
    error += data_rng.normal(0, .25, size=(n, 1))

    # The frozen parallel panel adds treatment before noise; the crossover panels
    # add it to the untreated outcome. Preserve that order for exact permutation ranks.
    y = mean + error
    if setting == 'power':
        effect = design.paths[observed] * treatment_effect(name, x)[:, None]
        y = (mean + effect) + error if name == 'parallel' else y + effect
    return design, x, y, observed, rngs


def shared_outcome_residuals(x, y):
    """Choose the linear ridge penalty by pooled leave-one-unit-out loss."""
    values = x - x.mean(axis=0)
    spread = values.std(axis=0)
    values /= np.where(spread > 0, spread, 1)
    gram = values.T @ values
    centered = y - y.mean(axis=0)
    n, width = values.shape
    best_error, best = np.inf, None
    for alpha in (.01, .03, .15):
        projection = cho_solve(cho_factor(gram + n * alpha * np.eye(width)), values.T)
        leverage = np.einsum('ij,ji->i', values, projection) + 1 / n
        residual = (centered - values @ (projection @ centered)) / (1 - leverage[:, None])
        error = np.mean(residual**2)
        if error < best_error:
            best_error, best = error, residual
    return best


def fit_error_covariance(name, residual):
    """Fit random intercept plus AR(1) noise without assignment labels."""
    transform = TRANSFORMS[name]
    transformed = residual @ transform.T
    entries, bases = NOISE_BASES[name]
    moments = (transformed.T @ transformed / len(residual))[entries]
    fits = [nnls(basis, moments) for basis in bases]
    best = int(np.argmin([loss for _, loss in fits]))
    (intercept, ar_variance), _ = fits[best]
    error = intercept * RANDOM_INTERCEPT + ar_variance * AR_COVARIANCES[best] + 1e-6 * IDENTITY
    return transformed, error, transform @ error @ transform.T


def boosted_tree(depth, n, seed):
    return GradientBoostingRegressor(n_estimators=20, learning_rate=.075, max_depth=depth,
                                    min_samples_leaf=max(5, int(.05 * n)), random_state=int(seed))


def fit_moments(x, responses, seed):
    """Fit each conditional second moment with a separate boosted stump model."""
    return np.column_stack([boosted_tree(1, len(x), seed).fit(x, y).predict(x)
                            for y in responses.T])


def fit_magnitude(x, residual, design, seed):
    """Estimate the unsigned effect using the design's residual-moment contrast."""
    name = design.name
    v = design.q * (1 - design.q)
    if name == 'parallel':
        contrast = np.array([-.5, -.5, .25, .25, .25, .25]) / v
        return np.sqrt(np.maximum(fit_moments(x, residual**2, seed) @ contrast, 0))

    transformed, error, covariance = fit_error_covariance(name, residual)
    if name == 'two_period_4plus2':
        # Remove predictable noise from the contrast across the two periods.
        contrast = np.array([.25, .25, .25, -1., .25]) / (2 * v)
        cross = covariance[:-1, -1]
        prediction = np.linalg.solve(covariance[:-1, :-1], cross)
        adjusted = transformed[:, -1] - transformed[:, :-1] @ prediction
        omega = covariance[-1, -1] - cross @ prediction
        fitted = fit_moments(x, adjusted[:, None]**2, seed)[:, 0]
        squared_effect = (fitted - omega) / (v * DIRECTION_NORM**2)
        treatment_covariance = v * DIRECTION[ADJACENT[0]] * DIRECTION[ADJACENT[1]]
    else:
        # Adjust within-cycle differences using cycle averages, then fit their products.
        contrast = np.array([-1/3, .5, -1/3, .5, -1/3]) / v
        cross = covariance[:3, 3:]
        prediction = np.linalg.solve(covariance[:3, :3], cross)
        adjusted = transformed[:, 3:] - transformed[:, :3] @ prediction
        omega = covariance[3:, 3:] - cross.T @ prediction
        a, b = TRIANGLE
        fitted = fit_moments(x, adjusted[:, a] * adjusted[:, b], seed)
        inverse = np.linalg.inv(omega)
        score_weight = v * inverse @ inverse
        weights = score_weight[TRIANGLE] * np.where(a == b, 1, 2)
        projection = weights / (v * np.trace(score_weight))
        squared_effect = (fitted - omega[TRIANGLE]) @ projection
        treatment_covariance = v * np.array([-1., 0., -1., 0., -1.])
    adjacent = error[ADJACENT] + squared_effect[:, None] * treatment_covariance
    magnitude = np.sqrt(np.maximum(adjacent @ contrast, 0))
    if np.any(magnitude > 0):
        return magnitude
    # If the adjustment gives zero everywhere, use the five raw adjacent moments.
    adjacent = fit_moments(x, residual[:, :-1] * residual[:, 1:], seed)
    return np.sqrt(np.maximum(adjacent @ contrast, 0))


def signed_contrast_statistics(outcomes, design, assignments):
    """Average treated-minus-control differences over visits with both arms."""
    variable = (design.p > 0) & (design.p < 1)
    p = design.p[variable]
    weights = (design.paths[:, variable] - p) / (p * (1 - p))
    scores = outcomes[:, variable] @ weights.T / variable.sum()
    return helpers.score_assignment_bank(scores, assignments)


def run_replication(name, sample_size, setting, replication_id):
    """Fit the four tests on the same simulated panel and return their p-values."""
    n = sample_size
    design, x, y, observed, rngs = generate_panel(name, n, setting, replication_id)
    residual = shared_outcome_residuals(x, y)
    _, _, bank_rng, split_rng, ss_rng, model_rng = rngs
    train = split_rng.permutation(n)[:n // 2]
    cate_seed, ss_seed = model_rng.integers(2**31 - 1, size=2)
    bank = np.vstack((observed, helpers.sample_sequence_assignments(design, n, PERMUTATIONS, bank_rng)))
    heldout, draws = helpers.conditional_sequence_assignments(design, observed, train, PERMUTATIONS, ss_rng)
    ss_bank = np.vstack((observed[heldout], draws))

    magnitude = fit_magnitude(x, residual, design, cate_seed)
    exposure = design.paths[observed[train]] - design.p
    response = (exposure * residual[train]).sum(axis=1) / np.sum(design.p * (1 - design.p))
    ss_learner = boosted_tree(SS_DEPTH[name][SAMPLE_SIZES.index(n)], len(train), ss_seed)
    signed = ss_learner.fit(x[train], response).predict(x[heldout])
    cate_scores = helpers.cate_path_scores(residual, magnitude, design)
    ss_scores = helpers.signed_path_scores(residual[heldout], signed, design)
    statistics = (
        helpers.score_assignment_bank(cate_scores, bank),
        signed_contrast_statistics(residual, design, bank),
        signed_contrast_statistics(y, design, bank),
        helpers.score_assignment_bank(ss_scores, ss_bank),
    )
    return tuple(helpers.randomization_pvalue(score[0], score[1:], relative_tolerance=0.)
                 for score in statistics)


def run_experiments(output_dir, jobs, replications=REPLICATIONS):
    """Write size and power tables for each of the three assignment designs."""
    with parallel_config(backend='loky', inner_max_num_threads=1), Parallel(n_jobs=jobs) as parallel:
        for name, directory in OUTPUT_NAMES.items():
            folder = Path(output_dir) / directory
            folder.mkdir(parents=True, exist_ok=True)
            for setting, first in REP_START[name].items():
                kappa = EFFECT_RMS[name] if setting == 'power' else 0.
                rows = []
                for n in SAMPLE_SIZES:
                    values = parallel(delayed(run_replication)(name, n, setting, replication_id)
                                      for replication_id in range(first, first + replications))
                    counts = (np.asarray(values) <= ALPHA).sum(axis=0)
                    for method, count in zip(METHODS, counts):
                        rate = count / replications
                        mcse = np.sqrt(rate * (1 - rate) / replications)
                        rows.append(dict(N=n, method=method, rejections=count, replications=replications,
                                         rate=rate, mcse=mcse, lower=rate - 2 * mcse,
                                         upper=rate + 2 * mcse, kappa=kappa))
                path = folder / f'{setting}.csv'
                pd.DataFrame(rows).sort_values(['N', 'method']).to_csv(path, index=False)
                print(f'Wrote {path}', flush=True)


def main(argv=None):
    args = helpers.parse_simulation_args(__doc__, OUTPUT, 'Run two panels per cell', argv)
    run_experiments(args.output, args.jobs, replications=2 if args.dry_run else REPLICATIONS)


if __name__ == '__main__':
    main()
