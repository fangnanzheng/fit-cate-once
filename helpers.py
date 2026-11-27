"""Designs, regression models, and randomization statistics used by the runners.

SADDesign encodes adoption cohorts. SequenceDesign encodes treatment paths.
The baseline tests at the end of the file use the same scoring conventions
as the CATE-assisted test.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import PolynomialFeatures, StandardScaler


DEFAULT_JOBS = 8  # Change this according to your device


def dry_run_output(output_dir: Path) -> Path:
    """Put the small run in a sibling dry_run folder."""
    output_dir = Path(output_dir).resolve()
    return output_dir.parent / "dry_run" / output_dir.name


def parse_simulation_args(description, output_dir, dry_run_help, argv=None):
    """Use the same output and worker conventions for all simulation drivers."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--output", type=Path, default=output_dir, help="Results directory")
    parser.add_argument("--jobs", type=int,
                        help=f"Parallel workers (default: {DEFAULT_JOBS}, or 1 for --dry-run)")
    parser.add_argument("--dry-run", action="store_true", help=dry_run_help)
    args = parser.parse_args(argv)
    if args.jobs is None:
        args.jobs = 1 if args.dry_run else DEFAULT_JOBS
    args.output = dry_run_output(args.output) if args.dry_run else args.output.resolve()
    return args


@dataclass(frozen=True)
class SADDesign:
    """Fixed cohort sizes for T adoption periods, followed by the never-treated cohort."""
    T: int
    counts_by_time: Sequence[int]

    def __post_init__(self) -> None:
        if self.T < 1:
            raise ValueError('T must be positive')
        if len(self.counts_by_time) != self.T + 1:
            raise ValueError('counts_by_time must have length T + 1')
        if any(int(count) != count for count in self.counts_by_time):
            raise ValueError('counts_by_time must contain integers')
        if any(count < 0 for count in self.counts_by_time):
            raise ValueError('counts_by_time must be nonnegative')
        if sum(self.counts_by_time) == 0:
            raise ValueError('the design must contain at least one unit')

    @property
    def N(self) -> int:
        return int(sum(self.counts_by_time))

    @property
    def pi(self) -> np.ndarray:
        probabilities = np.zeros(self.T + 2)
        probabilities[1:] = np.asarray(self.counts_by_time) / self.N
        return probabilities

    @property
    def pi_leq(self) -> np.ndarray:
        return np.cumsum(self.pi)

    def sample_A(self, rng: np.random.Generator) -> np.ndarray:
        assignments = np.concatenate([
            np.full(count, cohort, dtype=int)
            for cohort, count in enumerate(self.counts_by_time, start=1)
        ])
        rng.shuffle(assignments)
        return assignments


@dataclass(frozen=True)
class SequenceDesign:
    """Randomized paths with a fixed allocation count in each independent cycle.

    Row a of paths is the on/off treatment trajectory for assignment a.
    bits[a, c] indicates the assigned arm in cycle c, q is the fraction
    assigned arm 1, and p[t] is the marginal treatment probability at visit t.
    """
    name: str
    paths: np.ndarray
    bits: np.ndarray
    q: float
    p: np.ndarray

    @property
    def cycles(self) -> int:
        return self.bits.shape[1]


def sample_sequence_assignments(
    design: SequenceDesign, n: int, draws: int, rng: np.random.Generator, counts=None
) -> np.ndarray:
    """Draw path indices for all units, preserving arm counts within each cycle."""
    if counts is None:
        if not np.isclose(n * design.q, round(n * design.q)):
            raise ValueError('N times the allocation fraction must be an integer')
        counts = np.full(design.cycles, round(n * design.q), dtype=int)
    counts = np.asarray(counts)
    if (counts.shape != (design.cycles,) or np.any(counts < 0) or
            np.any(counts > n) or not np.array_equal(counts, counts.astype(int))):
        raise ValueError('Invalid per-cycle allocation counts')
    assignments = np.zeros((draws, n), dtype=np.uint8)
    for cycle, count in enumerate(counts.astype(int)):
        # A path index encodes the cycle assignments from most to least significant bit.
        bit = 1 << (design.cycles - cycle - 1)
        selected = np.argsort(rng.random((draws, n)), axis=1)[:, :count]
        assignments[np.arange(draws)[:, None], selected] += bit
    return assignments


def conditional_sequence_assignments(
    design: SequenceDesign, observed, train_indices, draws: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Fix training assignments and randomize the remaining slots among held-out units."""
    heldout = np.setdiff1d(np.arange(len(observed)), train_indices)
    counts = design.bits[np.asarray(observed)[heldout]].sum(axis=0)
    return heldout, sample_sequence_assignments(design, len(heldout), draws, rng, counts)


def permute_assignments(
    assignments: np.ndarray,
    indices: np.ndarray | None,
    rng: np.random.Generator,
    n_permutations: int,
) -> np.ndarray:
    """Shuffle labels inside the index set, or over all units when indices is None."""
    if indices is None:
        indices = np.arange(assignments.size)
    permutations = np.tile(assignments, (n_permutations, 1))
    for row in permutations:
        row[indices] = rng.permutation(row[indices])
    return permutations


def make_subgroups_by_quantiles(
    X: np.ndarray, K: int
) -> dict[int, np.ndarray]:
    cutoffs = np.quantile(X[:, 0], np.linspace(0, 1, K + 1)[1:-1])
    bins = np.concatenate(([-np.inf], cutoffs, [np.inf]))
    return {
        k: np.where((X[:, 0] > bins[k - 1]) & (X[:, 0] <= bins[k]))[0]
        for k in range(1, K + 1)
    }


DEFAULT_GBRT_PARAMS = {
    'n_estimators': 400,
    'learning_rate': 0.05,
    'max_depth': 1,
    'subsample': 0.8,
    'min_samples_leaf': 10,
}


class NadarayaWatsonRegressor:
    """Gaussian-kernel Nadaraya--Watson regression on a numeric design.

    Features should be on comparable scales. ``predict_training`` uses
    leave-one-out weights by default, avoiding interpolation of the moment
    targets used by RV/RC when the bandwidth is small.
    """

    def __init__(
        self,
        bandwidth: float = 1.0,
        *,
        leave_one_out: bool = True,
        batch_size: int = 512,
    ) -> None:
        if bandwidth <= 0:
            raise ValueError('bandwidth must be positive')
        if batch_size <= 0:
            raise ValueError('batch_size must be positive')
        self.bandwidth = float(bandwidth)
        self.leave_one_out = bool(leave_one_out)
        self.batch_size = int(batch_size)

    def fit(self, X: np.ndarray, y: np.ndarray):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        if X.ndim != 2 or y.ndim != 1 or len(X) != len(y):
            raise ValueError('X must be 2D and y must be a matching vector')
        if not np.isfinite(X).all() or not np.isfinite(y).all():
            raise ValueError('Nadaraya--Watson inputs must be finite')
        self.X_train_ = X.copy()
        self.y_train_ = y.copy()
        return self

    def _predict(self, X: np.ndarray, *, exclude_diagonal: bool) -> np.ndarray:
        if not hasattr(self, 'X_train_'):
            raise ValueError('Estimator has not been fitted')
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.X_train_.shape[1]:
            raise ValueError('X has an incompatible shape')
        predictions = np.empty(len(X), dtype=float)
        denominator_scale = 2 * self.bandwidth ** 2
        for start in range(0, len(X), self.batch_size):
            stop = min(start + self.batch_size, len(X))
            differences = X[start:stop, None, :] - self.X_train_[None, :, :]
            log_weights = -np.einsum(
                'bnp,bnp->bn', differences, differences
            ) / denominator_scale
            if exclude_diagonal:
                rows = np.arange(stop - start)
                log_weights[rows, start + rows] = -np.inf
            row_max = np.max(log_weights, axis=1, keepdims=True)
            finite = np.isfinite(row_max[:, 0])
            weights = np.zeros_like(log_weights)
            weights[finite] = np.exp(
                log_weights[finite] - row_max[finite]
            )
            totals = weights.sum(axis=1)
            valid = totals > 0
            block = np.full(stop - start, self.y_train_.mean())
            block[valid] = (
                weights[valid] @ self.y_train_ / totals[valid]
            )
            predictions[start:stop] = block
        return predictions

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._predict(X, exclude_diagonal=False)

    def predict_training(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        is_training_design = (
            X.shape == self.X_train_.shape
            and np.array_equal(X, self.X_train_)
        )
        return self._predict(
            X,
            exclude_diagonal=self.leave_one_out and is_training_design,
        )


def make_regressor(
    *,
    degree: int = 1,
    ridge_alpha: float = 0.001,
    option: str = 'parametric',
    random_state: int | None = 12345,
    gbrt_params: dict | None = None,
    learner: str | None = None,
    learner_params: dict | None = None,
):
    """Construct a nuisance regressor. The defaults are polynomial ridge or boosted trees."""
    if option == 'parametric':
        from sklearn.pipeline import make_pipeline

        return make_pipeline(
            PolynomialFeatures(degree=degree, include_bias=False),
            StandardScaler(),
            Ridge(alpha=ridge_alpha),
        )
    if option != 'nonparametric':
        raise ValueError(f'Unknown regression option: {option}')
    learner = (learner or 'gbrt').lower().replace('-', '_')
    if learner in {'constant', 'dummy', 'dummy_mean', 'mean'}:
        from sklearn.dummy import DummyRegressor

        params = {'strategy': 'mean', **(learner_params or {})}
        return DummyRegressor(**params)
    if learner in {'nw', 'nadaraya_watson'}:
        return NadarayaWatsonRegressor(**(learner_params or {}))
    if learner in {'gbrt', 'gradient_boosting'}:
        from sklearn.ensemble import GradientBoostingRegressor

        model_class = GradientBoostingRegressor
        defaults = {**DEFAULT_GBRT_PARAMS, **(gbrt_params or {})}
    elif learner in {'hist_gbrt', 'hist_gradient_boosting'}:
        from sklearn.ensemble import HistGradientBoostingRegressor

        model_class = HistGradientBoostingRegressor
        defaults = dict(max_iter=200, learning_rate=.05, max_leaf_nodes=15,
                        min_samples_leaf=10, l2_regularization=1.)
    elif learner in {'random_forest', 'rf', 'extra_trees', 'et'}:
        from sklearn.ensemble import ExtraTreesRegressor, RandomForestRegressor

        model_class = RandomForestRegressor if learner in {'random_forest', 'rf'} else ExtraTreesRegressor
        defaults = dict(n_estimators=200, min_samples_leaf=10, max_features=1., n_jobs=1)
    elif learner in {'lightgbm', 'lgbm'}:
        from lightgbm import LGBMRegressor

        model_class = LGBMRegressor
        defaults = dict(n_estimators=200, learning_rate=.03, num_leaves=15, min_child_samples=10,
                        reg_lambda=1., verbosity=-1, n_jobs=1, deterministic=True, force_col_wise=True)
    elif learner in {'xgboost', 'xgb'}:
        from xgboost import XGBRegressor

        model_class = XGBRegressor
        defaults = dict(n_estimators=200, learning_rate=.03, max_depth=2, min_child_weight=5,
                        subsample=.8, colsample_bytree=.8, reg_lambda=1., objective='reg:squarederror',
                        tree_method='hist', n_jobs=1)
    else:
        raise ValueError(f'Unknown nonparametric learner: {learner}')
    params = {**defaults, **(learner_params or {})}
    params.setdefault('random_state', random_state)
    return model_class(**params)


def fit_mu_models(
    X: np.ndarray,
    Y: np.ndarray,
    degree: int = 1,
    ridge_alpha: float = 0.001,
    *,
    option: str = 'parametric',
    random_state: int | None = 12345,
    gbrt_params: dict | None = None,
    learner: str | None = None,
    learner_params: dict | None = None,
) -> list:
    """Fit one outcome mean per visit, with a separate random seed for each visit."""
    models = []
    for t in range(Y.shape[1]):
        model = make_regressor(
            degree=degree,
            ridge_alpha=ridge_alpha,
            option=option,
            random_state=None if random_state is None else random_state + t,
            gbrt_params=gbrt_params,
            learner=learner,
            learner_params=learner_params,
        )
        model.fit(X, Y[:, t])
        models.append(model)
    return models


def predict_mu(models: list, X: np.ndarray) -> np.ndarray:
    return np.column_stack([
        (
            model.predict_training(X)
            if hasattr(model, 'predict_training')
            else model.predict(X)
        )
        for model in models
    ])


def feature_matrix(X, *, n_features=None, min_rows=0):
    """Check that covariates form a finite matrix of the expected dimensions."""
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[1] == 0 or X.shape[0] < min_rows:
        raise ValueError(f'X must be a two-dimensional array with at least {min_rows} rows')
    if n_features is not None and X.shape[1] != n_features:
        raise ValueError('Prediction X has the wrong number of features')
    if not np.isfinite(X).all():
        raise ValueError('X must be finite')
    return X


@dataclass
class StableMean:
    """Standardized polynomial Ridge with training-X-only EDF control.

    ``alpha_ = inf`` denotes the exact intercept-only limit when n=3.
    The intercept counts as one degree of freedom. No outcome-dependent
    tuning or evaluation-data standardization is performed.
    """
    polynomial_: PolynomialFeatures
    scaler_: StandardScaler
    ridge_: Ridge | None
    intercept_: float
    alpha_: float
    edf_: float
    n_features_in_: int

    def predict(self, X):
        X = feature_matrix(X, n_features=self.n_features_in_)
        if len(X) == 0:
            return np.empty(0, dtype=float)
        if self.ridge_ is None:
            prediction = np.full(len(X), self.intercept_)
        else:
            features = self.scaler_.transform(self.polynomial_.transform(X))
            if not np.isfinite(features).all():
                raise ValueError('Polynomial prediction features must be finite')
            prediction = np.asarray(self.ridge_.predict(features), dtype=float)
        if prediction.shape != (len(X),) or not np.isfinite(prediction).all():
            raise ValueError('Mean predictions must be finite and one-dimensional')
        return prediction


def fit_stable_mean(X, y, degree=3):
    """Fit a mean with EDF <= min(10, n/3), including its intercept.

    Alpha is at least .001 and otherwise is found by deterministic bisection
    of the training-X spectrum. Standardization and alpha selection use X
    only. Three rows imply the exact intercept-only limit (EDF=1).
    """
    X = feature_matrix(X, min_rows=3)
    y = np.asarray(y, dtype=float)
    if y.shape != (len(X),) or not np.isfinite(y).all():
        raise ValueError('y must be a finite vector aligned with training X')
    if isinstance(degree, bool) or int(degree) != degree or degree < 1:
        raise ValueError('degree must be a positive integer')
    polynomial = PolynomialFeatures(degree=int(degree), include_bias=False)
    expanded = polynomial.fit_transform(X)
    if not np.isfinite(expanded).all():
        raise ValueError('Polynomial training features must be finite')
    scaler = StandardScaler()
    standardized = scaler.fit_transform(expanded)
    centered = standardized - standardized.mean(axis=0)
    squares = np.linalg.svd(centered, compute_uv=False)**2
    if not np.isfinite(squares).all():
        raise ValueError('Training feature spectrum must be finite')
    cap = min(10., len(X)/3.)
    if cap <= 1.:
        return StableMean(polynomial, scaler, None, float(y.mean()),
                          float('inf'), 1., X.shape[1])

    def edf(alpha):
        return float(1. + np.sum(squares/(squares + alpha)))

    alpha = .001
    if edf(alpha) > cap:
        low, high = alpha, 1.
        while edf(high) > cap:
            high *= 2.
            if not np.isfinite(high):
                raise ValueError('Could not obtain a finite Ridge regularization')
        for _ in range(80):
            middle = (low + high)/2.
            if edf(middle) > cap:
                low = middle
            else:
                high = middle
        alpha = high
    ridge = Ridge(alpha=alpha, solver='svd')
    ridge.fit(standardized, y)
    fitted = StableMean(polynomial, scaler, ridge, float(ridge.intercept_),
                        float(alpha), edf(alpha), X.shape[1])
    fitted.predict(X)  # Validate the training predictions before scoring a randomization test.
    return fitted


def predict_moments(models, X):
    """Return one fitted moment per column at the supplied covariates."""
    prediction = np.column_stack([model.predict(X) for model in models])
    if prediction.shape != (len(X), len(models)) or not np.isfinite(prediction).all():
        raise ValueError('Moment predictions must be finite and aligned')
    return prediction


def _candidate_residual_trajectories(design: SADDesign) -> np.ndarray:
    T = design.T
    trajectories = np.zeros((T + 1, T, T))
    for candidate in range(1, T + 2):
        for time in range(1, T + 1):
            for lag in range(time):
                cohort = time - lag
                trajectories[candidate - 1, time - 1, lag] = (
                    (candidate == cohort) - design.pi[cohort]
                )
    return trajectories


def _candidate_trajectory_fits(
    design: SADDesign, tau: np.ndarray
) -> np.ndarray:
    return np.einsum(
        'atl,nl->nat', _candidate_residual_trajectories(design), tau
    )


def _least_squares_sign(inner_product: np.ndarray) -> np.ndarray:
    """Choose the orientation closest to the residual trajectory, keeping +1 on ties."""
    return np.where(inner_product >= 0, 1.0, -1.0)


def orient_cate_for_assignments(
    design: SADDesign,
    residuals: np.ndarray,
    tau_pm: np.ndarray,
    assignments: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Orient unsigned CATEs conditional on observed or simulated assignments.

    For each unit and assignment, this evaluates the two global orientations
    of ``tau_pm`` in the manuscript's residual-trajectory squared loss.  A
    zero inner product is resolved toward the stored representative (+1).
    """
    residuals = np.asarray(residuals, dtype=float)
    tau_pm = np.asarray(tau_pm, dtype=float)
    assignments = np.asarray(assignments)
    expected_shape = (design.N, design.T)
    if residuals.shape != expected_shape or tau_pm.shape != expected_shape:
        raise ValueError('residuals and tau_pm must have shape (N, T)')
    if not np.isfinite(residuals).all() or not np.isfinite(tau_pm).all():
        raise ValueError('residuals and tau_pm must be finite')
    N = design.N
    if assignments.ndim not in (1, 2) or assignments.shape[-1] != N:
        raise ValueError('assignments must have shape (N,) or (B, N)')
    if not np.isfinite(assignments).all():
        raise ValueError('assignments must be finite')
    integer_assignments = assignments.astype(int)
    if not np.array_equal(assignments, integer_assignments):
        raise ValueError('assignments must be integer-valued')
    if np.any(
        (integer_assignments < 1) | (integer_assignments > design.T + 1)
    ):
        raise ValueError('assignments must lie in {1, ..., T + 1}')

    fitted = _candidate_trajectory_fits(design, tau_pm)
    scores = np.einsum('nt,nat->na', residuals, fitted)
    candidate_indices = integer_assignments - 1
    if assignments.ndim == 1:
        selected_scores = scores[np.arange(N), candidate_indices]
    else:
        selected_scores = scores[
            np.arange(N)[None, :], candidate_indices
        ]
    signs = _least_squares_sign(selected_scores)
    return signs[..., None] * tau_pm, signs


def signed_path_scores(residual, signed_effect, design: SequenceDesign) -> np.ndarray:
    """Unit-by-path LR scores for a common on-treatment effect over visits.

    signed_effect may be a vector (SS predicts one effect per unit) or a
    unit-by-path matrix (RT(CATE) chooses an orientation for each path).
    """
    tau = np.asarray(signed_effect)
    if tau.ndim == 1:
        tau = tau[:, None]
    linear = 2 * tau * (residual @ design.paths.T)
    quadratic = tau ** 2 * (design.paths @ (2 * design.p - 1))[None, :]
    return (linear + quadratic) / design.paths.shape[1]


def cate_path_scores(residual, magnitude, design: SequenceDesign) -> np.ndarray:
    """Orient each unit's fitted magnitude for each candidate path and score it."""
    magnitude = np.asarray(magnitude)[:, None]
    inner_product = (residual @ (design.paths - design.p).T) * magnitude
    signed_effect = _least_squares_sign(inner_product) * magnitude
    return signed_path_scores(residual, signed_effect, design)


def score_assignment_bank(table: np.ndarray, assignments: np.ndarray) -> np.ndarray:
    """Select a path score per unit and average over units in each allocation."""
    return table[np.arange(table.shape[0])[None, :], assignments].mean(axis=1)


def randomization_pvalue(observed: float, permuted: np.ndarray, *, relative_tolerance: float = 1e-12) -> float:
    """Plus-one upper-tail p-value, with zero tolerance for exact ties only."""
    permuted = np.asarray(permuted, dtype=float)
    if not np.isfinite(observed) or not np.all(np.isfinite(permuted)):
        raise ValueError('Randomization scores must all be finite')
    if permuted.ndim != 1 or len(permuted) == 0:
        raise ValueError('Randomization bank must be a nonempty vector')
    tolerance = relative_tolerance * max(1., abs(float(observed)))
    return (1 + np.count_nonzero(permuted >= observed - tolerance)) / (len(permuted) + 1)


@dataclass
class LikelihoodScoreComponents:
    design: SADDesign
    Y: np.ndarray
    tau_hat: np.ndarray
    tau_pm_hat: np.ndarray | None
    mu_hat: np.ndarray
    mu0_hat: np.ndarray
    residuals: np.ndarray


def untreated_mean_from_tau(
    design: SADDesign,
    mu_hat: np.ndarray,
    tau_hat: np.ndarray,
) -> np.ndarray:
    """Construct the untreated mean for one or more signed CATE arrays."""
    if tau_hat.shape[-2:] != mu_hat.shape:
        raise ValueError('tau_hat must end with shape (N, T)')
    mu0_hat = np.broadcast_to(mu_hat, tau_hat.shape).copy()
    for time in range(1, design.T + 1):
        mu0_hat[..., time - 1] -= np.sum(
            design.pi[1: time + 1][::-1] * tau_hat[..., :time],
            axis=-1,
        )
    return mu0_hat


def _supplied_mean_predictions(mu_hat: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Check explicit full-panel predictions without caching caller objects."""
    predictions = np.asarray(mu_hat, dtype=float)
    if predictions.shape != np.shape(Y):
        raise ValueError('mu_hat must have the same shape as Y')
    if not np.isfinite(predictions).all():
        raise ValueError('mu_hat must contain only finite predictions')
    return predictions


def build_likelihood_score_components(
    design: SADDesign,
    X: np.ndarray,
    Y: np.ndarray,
    mu_models: list,
    tau_hat: np.ndarray,
    *,
    tau_pm_hat: np.ndarray | None = None,
    mu_hat: np.ndarray | None = None,
) -> LikelihoodScoreComponents:
    """Build scores, optionally using caller-supplied full-panel mean predictions."""
    mu_hat = (
        predict_mu(mu_models, X)
        if mu_hat is None
        else _supplied_mean_predictions(mu_hat, Y)
    )
    tau_hat = np.asarray(tau_hat, dtype=float)
    if tau_hat.shape != mu_hat.shape:
        raise ValueError('tau_hat must have shape (N, T)')
    if tau_pm_hat is not None:
        tau_pm_hat = np.asarray(tau_pm_hat, dtype=float)
        if tau_pm_hat.shape != mu_hat.shape:
            raise ValueError('tau_pm_hat must have shape (N, T)')
    mu0_hat = untreated_mean_from_tau(design, mu_hat, tau_hat)
    return LikelihoodScoreComponents(
        design=design,
        Y=Y,
        tau_hat=tau_hat,
        tau_pm_hat=tau_pm_hat,
        mu_hat=mu_hat,
        mu0_hat=mu0_hat,
        residuals=Y - mu_hat,
    )


def _permutation_likelihood_score_inputs(
    permutations: np.ndarray,
    components: LikelihoodScoreComponents,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Construct assignment-oriented CATEs and untreated means."""
    if components.tau_pm_hat is None:
        return None
    tau_hat = orient_cate_for_assignments(
        components.design,
        components.residuals,
        components.tau_pm_hat,
        permutations,
    )[0]
    mu0_hat = untreated_mean_from_tau(
        components.design,
        components.mu_hat,
        tau_hat,
    )
    return tau_hat, mu0_hat


def _subset(array: np.ndarray, subset) -> np.ndarray:
    return array if subset is None else array[subset]


def likelihood_score_terms(
    components: LikelihoodScoreComponents,
    time: int,
    lag: int,
    subset=None,
) -> np.ndarray:
    tau = _subset(components.tau_hat, subset)[:, lag]
    residual = (
        _subset(components.Y, subset)[:, time - 1]
        - _subset(components.mu0_hat, subset)[:, time - 1]
    )
    return 2 * tau * residual - tau ** 2


def likelihood_score_stat_tl_from_A(
    assignments: np.ndarray,
    components: LikelihoodScoreComponents,
    t: int,
    l: int,
    subset=None,
) -> float:
    return float(
        np.mean(
            (_subset(assignments, subset) == t)
            * likelihood_score_terms(components, t + l, l, subset)
        )
    )


def _likelihood_score_stats_tl_from_perms(
    permutations: np.ndarray,
    components: LikelihoodScoreComponents,
    t: int,
    l: int,
    subset,
    permutation_inputs: tuple[np.ndarray, np.ndarray] | None,
) -> np.ndarray:
    assignments = permutations if subset is None else permutations[:, subset]
    if permutation_inputs is None:
        return (
            (assignments == t).astype(float)
            @ likelihood_score_terms(components, t + l, l, subset)
        ) / assignments.shape[1]

    tau, mu0_hat = permutation_inputs
    if subset is not None:
        tau = tau[:, subset]
        mu0_hat = mu0_hat[:, subset]
    tau_l = tau[..., l]
    residual = (
        _subset(components.Y, subset)[None, :, t + l - 1]
        - mu0_hat[..., t + l - 1]
    )
    score_terms = 2 * tau_l * residual - tau_l ** 2
    return ((assignments == t).astype(float) * score_terms).mean(axis=1)


def _equal_lag_average(periods, contrast):
    """Average cohorts within each lag, then give every lag equal weight."""
    by_lag = [
        np.mean([contrast(t, lag) for t in range(1, periods - lag + 1)], axis=0)
        for lag in range(periods)
    ]
    return np.mean(by_lag, axis=0)


def likelihood_score_stat_global_from_A(
    assignments: np.ndarray,
    components: LikelihoodScoreComponents,
    subset=None,
) -> float:
    return float(_equal_lag_average(
        components.design.T,
        lambda t, lag: likelihood_score_stat_tl_from_A(assignments, components, t, lag, subset),
    ))


def likelihood_score_stats_global_from_perms(
    permutations: np.ndarray,
    components: LikelihoodScoreComponents,
    subset=None,
) -> np.ndarray:
    permutation_inputs = _permutation_likelihood_score_inputs(permutations, components)
    return _equal_lag_average(
        components.design.T,
        lambda t, lag: _likelihood_score_stats_tl_from_perms(
            permutations, components, t, lag, subset, permutation_inputs,
        ),
    )


def dm_stat_tl_from_A(
    assignments: np.ndarray,
    Y: np.ndarray,
    t: int,
    l: int,
    subset=None,
) -> float:
    time = t + l
    assignments, Y = _subset(assignments, subset), _subset(Y, subset)
    treated, control = assignments == t, assignments > time
    if not treated.any() or not control.any():
        return 0.0
    return float(
        Y[treated, time - 1].mean() - Y[control, time - 1].mean()
    )


def dm_stats_tl_from_perms(
    permutations: np.ndarray,
    Y: np.ndarray,
    t: int,
    l: int,
    subset=None,
) -> np.ndarray:
    time = t + l
    assignments = permutations if subset is None else permutations[:, subset]
    outcome = Y[:, time - 1] if subset is None else Y[subset, time - 1]
    treated = (assignments == t).astype(float)
    control = (assignments > time).astype(float)
    n_treated = treated.sum(axis=1)
    n_control = control.sum(axis=1)
    supported = (n_treated > 0) & (n_control > 0)
    treated_mean = np.divide(
        treated @ outcome,
        n_treated,
        out=np.zeros(permutations.shape[0]),
        where=supported,
    )
    control_mean = np.divide(
        control @ outcome,
        n_control,
        out=np.zeros(permutations.shape[0]),
        where=supported,
    )
    return treated_mean - control_mean


def dm_stat_global_from_A(
    assignments: np.ndarray,
    Y: np.ndarray,
    T: int,
    subset=None,
) -> float:
    """Average equally over lags and, within each lag, over its cohorts."""
    return float(_equal_lag_average(
        T, lambda t, lag: dm_stat_tl_from_A(assignments, Y, t, lag, subset),
    ))


def dm_stats_global_from_perms(
    permutations: np.ndarray, Y: np.ndarray, T: int, subset=None,
) -> np.ndarray:
    """Apply the equal-lag statistic to each draw, scoring empty arms as zero."""
    assignments = permutations if subset is None else permutations[:, subset]
    outcomes = Y if subset is None else Y[subset]
    return _equal_lag_average(
        T, lambda t, lag: dm_stats_tl_from_perms(assignments, outcomes, t, lag),
    )


# ---------------------------------------------------------------------------
# Baseline randomization-test wrappers
# ---------------------------------------------------------------------------

def dm_observed_global(
    A: np.ndarray, Y: np.ndarray, design: SADDesign, subset=None
) -> float:
    return dm_stat_global_from_A(A, Y, design.T, subset)


@dataclass
class CAResult:
    """Covariate-adjusted outcome residuals."""

    Y_adj: np.ndarray


def fit_ca(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    option: str,
    mu_hat: np.ndarray | None = None,
) -> CAResult:
    """Fit adjustment means unless matching full-panel predictions are supplied."""
    if mu_hat is None:
        models = fit_mu_models(X, Y, option=option)
        mu_hat = predict_mu(models, X)
    else:
        mu_hat = _supplied_mean_predictions(mu_hat, Y)
    return CAResult(Y - mu_hat)


def ca_observed_global(
    A: np.ndarray,
    Y: np.ndarray,
    design: SADDesign,
    subset=None,
) -> float:
    return dm_stat_global_from_A(A, Y, design.T, subset)


@dataclass
class SSSplit:
    test_idx: np.ndarray
    comps: LikelihoodScoreComponents


def fit_ss_moment_models(X, residuals, assignments, design, *, seed, option='nonparametric',
                         degree=1, gbrt_params=None):
    """Fit the signed first moments using only the estimation sample."""
    for t in range(1, design.T + 1):
        for lag in range(t):
            cohort = t - lag
            target = residuals[:, t - 1] * ((assignments == cohort) - design.pi[cohort])
            if not np.isfinite(target).all():
                raise ValueError('Training moments must be finite')
            model = make_regressor(
                degree=degree, option=option,
                random_state=None if seed is None else seed + 1000 * t + lag,
                gbrt_params=gbrt_params,
            )
            yield (t, lag), model.fit(X, target)


def later_cohort_shares(design):
    """Compute not-yet-treated shares from integer cohort counts."""
    remaining = np.cumsum(np.asarray(design.counts_by_time)[::-1])[::-1]
    return remaining / design.N


def signed_cate_from_moments(moments, design, later_shares, *, unsupported=0.):
    """Invert the first-moment equations and average over supported times."""
    probabilities = design.pi
    tau = np.full((len(moments[1, 0]), design.T), unsupported)
    for lag in range(design.T):
        estimates = []
        for t in range(lag + 1, design.T + 1):
            cohort = t - lag
            if later_shares[t] > 0 and probabilities[cohort] > 0:
                correction = sum(moments[t, j] for j in range(t)) / later_shares[t]
                estimates.append(moments[t, lag] / probabilities[cohort] + correction)
        if estimates:
            tau[:, lag] = np.mean(estimates, axis=0)
    return tau


@dataclass
class SSMomentFit:
    design: SADDesign
    models: dict
    later_shares: np.ndarray
    supported_lags: np.ndarray
    n_features: int

    def predict(self, X):
        X = feature_matrix(X, n_features=self.n_features)
        if len(X) == 0:
            return np.empty((0, self.design.T))
        predictions = predict_moments(list(self.models.values()), X)
        moments = {key: predictions[:, j] for j, key in enumerate(self.models)}
        tau = signed_cate_from_moments(moments, self.design, self.later_shares, unsupported=np.nan)
        if not np.isfinite(tau[:, self.supported_lags]).all():
            raise ValueError('Supported SS predictions must be finite')
        return tau


def fit_conditional_ss(X, residuals, assignments, design, *, seed, gbrt_params):
    """Fit the sample-splitting baseline for a focal comparison."""
    models = dict(fit_ss_moment_models(X, residuals, assignments, design, seed=seed, gbrt_params=gbrt_params))
    later_shares = later_cohort_shares(design)
    supported = np.zeros(design.T, dtype=bool)
    for t, lag in models:
        if design.counts_by_time[t - lag - 1] > 0 and later_shares[t] > 0:
            supported[lag] = True
    return SSMomentFit(design, models, later_shares, supported, X.shape[1])


def ss_fit_tau(
    X: np.ndarray,
    Y: np.ndarray,
    A: np.ndarray,
    design: SADDesign,
    estimation_idx: np.ndarray,
    mu_models: list,
    *,
    option: str,
    basis_degree: int,
    random_state: int | None,
    gbrt_params: dict | None = None,
) -> np.ndarray:
    x_train = X[estimation_idx]
    residuals = Y[estimation_idx] - predict_mu(mu_models, x_train)
    models = fit_ss_moment_models(
        x_train, residuals, A[estimation_idx], design,
        seed=random_state, option=option, degree=basis_degree, gbrt_params=gbrt_params,
    )
    moments = {key: model.predict(X) for key, model in models}
    return signed_cate_from_moments(moments, design, 1 - design.pi_leq)


def fit_ss_split(
    X: np.ndarray,
    Y: np.ndarray,
    A: np.ndarray,
    design: SADDesign,
    *,
    option: str,
    split_seed: int,
    basis_degree: int = 1,
    mu_models: list | None = None,
    mu_hat: np.ndarray | None = None,
    gbrt_params: dict | None = None,
) -> SSSplit:
    """Fit one split, optionally reusing matched assignment-free mean models.

    Supplied ``mu_hat`` contains full-panel predictions from those models and
    only replaces the full-panel score prediction. The treatment-moment fit
    retains prediction on its estimation subset, including learner-specific
    training-prediction behavior. Missing models are fitted as before.
    """
    if mu_hat is not None:
        mu_hat = _supplied_mean_predictions(mu_hat, Y)
    rng = np.random.default_rng(split_seed)
    estimation_idx, test_idx = np.split(
        rng.permutation(X.shape[0]), [X.shape[0] // 2]
    )
    if mu_models is None:
        mu_models = fit_mu_models(X, Y, option=option, gbrt_params=gbrt_params)
    tau = ss_fit_tau(
        X,
        Y,
        A,
        design,
        estimation_idx,
        mu_models,
        option=option,
        basis_degree=basis_degree,
        random_state=split_seed,
        gbrt_params=gbrt_params,
    )
    components = build_likelihood_score_components(
        design,
        X,
        Y,
        mu_models,
        tau,
        mu_hat=mu_hat,
    )
    return SSSplit(test_idx, components)


def _heldout_indices(split: SSSplit, subgroup):
    if subgroup is None:
        return split.test_idx
    return np.intersect1d(split.test_idx, subgroup)


def ss_permutations(split: SSSplit, assignments, rng, n_permutations, subgroup=None):
    """Shuffle assignments only within the held-out units eligible for this test."""
    indices = _heldout_indices(split, subgroup)
    return permute_assignments(assignments, indices, rng, n_permutations)


def ss_global_statistic(split: SSSplit, assignments, subgroup=None):
    """Score the observed allocation or a bank of shuffles on the held-out units."""
    indices = _heldout_indices(split, subgroup)
    if assignments.ndim == 1:
        return likelihood_score_stat_global_from_A(assignments, split.comps, indices)
    return likelihood_score_stats_global_from_perms(assignments, split.comps, indices)
