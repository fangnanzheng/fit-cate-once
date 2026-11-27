"""Fit unsigned conditional average treatment effects (CATEs) from a panel.

fit_rv uses residual variances for effects that are constant across lags.
fit_rc uses residual covariances for lag-specific effects. Both fit outcome
means first and return the unsigned effects alongside the outcome residuals.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial

import numpy as np
from scipy.optimize import least_squares
from sklearn.preprocessing import PolynomialFeatures

from helpers import (
    SADDesign,
    feature_matrix,
    predict_moments,
    fit_mu_models,
    make_regressor,
    predict_mu,
)


@dataclass
class RCResult:
    """Assignment-free RV or RC fit from residual second moments.

    ``tau_pm_hat`` stores one representative of the unsigned equivalence
    class ``{tau, -tau}``, preserving relative signs across lags.  Sign
    orientation is a separate, assignment-conditioned step implemented in
    :func:`helpers.orient_cate_for_assignments`.
    """

    mu_models: list
    tau_pm_hat: np.ndarray
    residuals: np.ndarray
    tau_pm_eval: np.ndarray | None = field(default=None, kw_only=True)

    def __post_init__(self) -> None:
        self.tau_pm_hat = np.asarray(self.tau_pm_hat, dtype=float)
        self.residuals = np.asarray(self.residuals, dtype=float)
        if self.tau_pm_hat.ndim != 2:
            raise ValueError('tau_pm_hat must have shape (N, T)')
        if self.residuals.shape != self.tau_pm_hat.shape:
            raise ValueError(
                'residuals and tau_pm_hat must have the same shape'
            )
        if self.tau_pm_eval is not None:
            self.tau_pm_eval = np.asarray(self.tau_pm_eval, dtype=float)
            if self.tau_pm_eval.ndim != 2 or self.tau_pm_eval.shape[1] != self.residuals.shape[1]:
                raise ValueError('tau_pm_eval must have shape (n_eval, T)')


@dataclass(kw_only=True)
class RVResult(RCResult):
    """The raw variance slope is retained before clipping and square-rooting."""

    tau_squared_raw: np.ndarray


MOMENT_GBRT_PARAMS = {
    'n_estimators': 300,
    'learning_rate': 0.03,
    'max_depth': 1,
    'subsample': 0.8,
    'min_samples_leaf': 10,
}


def _symmetrize(matrix: np.ndarray) -> np.ndarray:
    return (matrix + matrix.T) / 2


def _prox_psd_trace(
    matrix: np.ndarray, step: float, penalty: float
) -> np.ndarray:
    values, vectors = np.linalg.eigh(_symmetrize(matrix))
    values = np.maximum(values - step * penalty, 0)
    return _symmetrize((vectors * values) @ vectors.T)


def _optimize_psd(
    initial: np.ndarray,
    loss,
    gradient,
    *,
    penalty: float,
    max_iters: int,
) -> np.ndarray:
    """Minimize the moment loss with a trace penalty on a positive semidefinite matrix."""
    matrix = _symmetrize(initial)
    smooth_value = loss(matrix)
    step = 20.0
    for _ in range(max_iters):
        grad = _symmetrize(gradient(matrix))
        trial_step = step
        candidate = matrix
        for _ in range(40):
            proposed = _prox_psd_trace(
                matrix - trial_step * grad, trial_step, penalty
            )
            difference = proposed - matrix
            proposed_smooth_value = loss(proposed)
            majorizer = (
                smooth_value
                + np.sum(grad * difference)
                + np.sum(difference ** 2) / (2 * trial_step)
            )
            if proposed_smooth_value <= majorizer + 1e-12:
                candidate = proposed
                break
            trial_step *= 0.5
        relative_change = np.linalg.norm(candidate - matrix) / max(
            1.0, np.linalg.norm(matrix)
        )
        matrix = candidate
        step = trial_step * 1.05
        smooth_value = loss(matrix)
        if relative_change < 1e-5:
            break
    return matrix


def _principal_factor(matrix: np.ndarray) -> np.ndarray:
    values, vectors = np.linalg.eigh(_symmetrize(matrix))
    index = np.argmax(values)
    factor = (
        np.sqrt(values[index]) * vectors[:, index]
        if values[index] > 0
        else np.zeros(matrix.shape[0])
    )
    return _canonicalize_global_sign(factor)


def _canonicalize_global_sign(vector: np.ndarray) -> np.ndarray:
    """Choose a deterministic representative of ``{vector, -vector}``.

    The largest-magnitude coordinate is made nonnegative.  This preserves all
    relative signs, is invariant to an eigensolver's arbitrary global sign,
    and leaves the zero vector unchanged.
    """

    vector = np.asarray(vector, dtype=float)
    if vector.ndim != 1:
        raise ValueError('a CATE factor must be one-dimensional')
    if vector.size == 0:
        return vector.copy()
    anchor = int(np.argmax(np.abs(vector)))
    return -vector if vector[anchor] < 0 else vector.copy()


def _smoothing_weights(smoother, x, x_eval, alpha):
    weights = np.asarray(smoother(x, x_eval, alpha), dtype=float)
    if weights.shape != (len(x_eval), len(x)) or not np.isfinite(weights).all():
        raise ValueError('A linear smoother must return finite evaluation-by-training weights')
    return weights


@dataclass
class _SmoothedMean:
    x_train: np.ndarray
    response: np.ndarray
    smoother: object
    alpha: float

    def predict(self, x):
        return _smoothing_weights(self.smoother, self.x_train, x, self.alpha) @ self.response


def _fit_residuals(
    X: np.ndarray,
    Y: np.ndarray,
    *,
    option: str,
    degree: int,
    ridge_alpha: float,
    random_state: int | None,
    gbrt_params: dict | None,
    learner: str | None,
    learner_params: dict | None,
    smoother=None,
) -> tuple[list, np.ndarray]:
    if smoother is not None:
        weights = _smoothing_weights(smoother, X, X, ridge_alpha)
        models = [_SmoothedMean(X, y, smoother, ridge_alpha) for y in Y.T]
        return models, Y - weights @ Y
    models = fit_mu_models(
        X, Y, degree, ridge_alpha, option=option, random_state=random_state,
        gbrt_params=gbrt_params, learner=learner, learner_params=learner_params,
    )
    return models, Y - predict_mu(models, X)


def _fit_targets(
    X: np.ndarray,
    targets: np.ndarray,
    *,
    option: str,
    degree: int,
    ridge_alpha: float,
    random_state: int | None,
    gbrt_params: dict | None,
    learner: str | None,
    learner_params: dict | None,
    smoother=None,
    X_eval=None,
) -> np.ndarray:
    """Fit each target on the training rows and append any evaluation predictions."""
    if smoother is not None:
        predictions = _smoothing_weights(smoother, X, X, ridge_alpha) @ targets
        if X_eval is not None and len(X_eval):
            evaluation = _smoothing_weights(smoother, X, X_eval, ridge_alpha) @ targets
            predictions = np.vstack((predictions, evaluation))
        return predictions
    n_eval = 0 if X_eval is None else len(X_eval)
    predictions = np.empty((len(X) + n_eval, targets.shape[1]))
    for column in range(targets.shape[1]):
        model = make_regressor(
            degree=degree,
            ridge_alpha=ridge_alpha,
            option=option,
            random_state=(
                None if random_state is None else random_state + column
            ),
            gbrt_params=gbrt_params,
            learner=learner,
            learner_params=learner_params,
        )
        model.fit(X, targets[:, column])
        predictions[:len(X), column] = (
            model.predict_training(X)
            if hasattr(model, 'predict_training')
            else model.predict(X)
        )
        if n_eval:
            predictions[len(X):, column] = model.predict(X_eval)
    return predictions


def _validate_panel(
    X: np.ndarray, Y: np.ndarray, design: SADDesign
) -> tuple[np.ndarray, np.ndarray]:
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    if X.ndim != 2:
        raise ValueError('X must be a two-dimensional array')
    if Y.shape != (len(X), design.T):
        raise ValueError('Y must have shape (N, design.T)')
    if len(X) != design.N:
        raise ValueError('the panel size must match the randomized design')
    if not np.isfinite(X).all() or not np.isfinite(Y).all():
        raise ValueError('X and Y must be finite')
    return X, Y


def diagonal_moment_slope(second_moments, design: SADDesign):
    """Regress each unit's residual variances on treatment variance across visits."""
    treated_share = design.pi_leq[1:design.T + 1]
    variance = treated_share * (1 - treated_share)
    centered_variance = variance - variance.mean()
    design_variation = np.sum(centered_variance ** 2)
    if design_variation <= np.finfo(float).eps:
        raise ValueError(
            'diagonal moments do not identify the effect magnitude: '
            'v_t is constant over time'
        )
    centered_moments = second_moments - second_moments.mean(axis=1)[:, None]
    # Denominator-squared weighting aggregates the period-specific ratios;
    # equivalently, this is the least-squares slope of c_t on v_t.
    return centered_moments @ centered_variance / design_variation


def fit_rv(
    X: np.ndarray,
    Y: np.ndarray,
    design: SADDesign,
    *,
    option: str,
    mu_option: str | None = None,
    mu_degree: int = 1,
    b_degree: int = 1,
    ridge_alpha: float = 0.001,
    moment_ridge_alpha: float | None = None,
    mu_gbrt_params: dict | None = None,
    moment_gbrt_params: dict | None = None,
    mu_learner: str | None = None,
    moment_learner: str | None = None,
    mu_learner_params: dict | None = None,
    moment_learner_params: dict | None = None,
    random_state: int | None = 0,
    mu_smoother=None,
    moment_smoother=None,
) -> RVResult:
    """Fit the lag-invariant diagonal-moment estimator.

    Optional linear smoothers map (training X, prediction X, total ridge
    penalty) to a matrix of prediction weights for the corresponding stage.
    """
    X, Y = _validate_panel(X, Y, design)
    models, residuals = _fit_residuals(
        X, Y, option=mu_option or option, degree=mu_degree, ridge_alpha=ridge_alpha,
        random_state=random_state, gbrt_params=mu_gbrt_params, learner=mu_learner,
        learner_params=mu_learner_params, smoother=mu_smoother,
    )
    second_moments = _fit_targets(
        X,
        residuals ** 2,
        option=option,
        degree=b_degree,
        ridge_alpha=ridge_alpha if moment_ridge_alpha is None else moment_ridge_alpha,
        random_state=random_state,
        gbrt_params=moment_gbrt_params or MOMENT_GBRT_PARAMS,
        learner=moment_learner,
        learner_params=moment_learner_params,
        smoother=moment_smoother,
    )
    tau_squared = diagonal_moment_slope(second_moments, design)
    magnitude = np.sqrt(np.maximum(tau_squared, 0))
    tau = np.repeat(magnitude[:, None], design.T, axis=1)
    return RVResult(models, tau, residuals, tau_squared_raw=tau_squared)


def rc_moment_matrices(design: SADDesign) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Build H[t,s] so the predicted off-diagonal moment is tau.T @ H[t,s] @ tau."""
    T, pi = design.T, design.pi
    pairs = [(t, s) for t in range(2, T + 1) for s in range(1, t)]

    # At visit t, the lag probabilities are pi[t], ..., pi[1], then zeros.
    lag_probabilities = np.zeros((T + 1, T))
    for t in range(1, T + 1):
        lag_probabilities[t, :t] = pi[1:t + 1][::-1]

    matrices = []
    for t, s in pairs:
        # A single adoption contributes lag t-a at t and lag s-a at s.
        joint = np.zeros((T, T))
        for cohort in range(1, s + 1):
            joint[t - cohort, s - cohort] = pi[cohort]
        independent = np.outer(lag_probabilities[t], lag_probabilities[s])
        matrices.append(_symmetrize(joint - independent))
    return pairs, np.stack(matrices)


def _symmetrize_batch(matrix):
    return (matrix + matrix.swapaxes(-1, -2)) / 2


def _loss_batch(matrix, matrices, targets):
    error = np.einsum('jab,nab->nj', matrices, matrix) - targets
    return np.sum(error ** 2, axis=1)


def _gradient_batch(matrix, matrices, targets):
    error = np.einsum('jab,nab->nj', matrices, matrix) - targets
    # A batch of vector-by-matrix products, preserving each unit's contraction.
    return 2 * np.matmul(
        error[:, None, :], matrices.reshape(len(matrices), -1)
    )[:, 0, :].reshape(matrix.shape)


def optimize_psd_batch(targets, matrices, *, penalty, max_iters):
    """Batch linear algebra; keep independent step/backtracking/stopping state."""
    count, dimension = len(targets), matrices.shape[1]
    matrix = np.zeros((count, dimension, dimension))
    smooth_value = _loss_batch(matrix, matrices, targets)
    step = np.full(count, 20.0)
    active = np.arange(count)
    for _ in range(max_iters):
        if not len(active):
            break
        current = matrix[active]
        grad = _symmetrize_batch(_gradient_batch(current, matrices, targets[active]))
        trial_step = step[active].copy()
        candidate = current.copy()
        pending = np.arange(len(active))
        for _ in range(40):
            if not len(pending):
                break
            proposed = current[pending] - trial_step[pending, None, None] * grad[pending]
            eig_values, vectors = np.linalg.eigh(_symmetrize_batch(proposed))
            eig_values = np.maximum(
                eig_values - trial_step[pending, None] * penalty, 0
            )
            proposed = _symmetrize_batch(
                (vectors * eig_values[:, None, :]) @ vectors.swapaxes(-1, -2)
            )
            difference = proposed - current[pending]
            proposed_smooth_value = _loss_batch(proposed, matrices, targets[active[pending]])
            majorizer = (
                smooth_value[active[pending]]
                + np.sum(grad[pending] * difference, axis=(1, 2))
                + np.sum(difference ** 2, axis=(1, 2)) / (2 * trial_step[pending])
            )
            accepted = proposed_smooth_value <= majorizer + 1e-12
            accepted_positions = pending[accepted]
            candidate[accepted_positions] = proposed[accepted]
            pending = pending[~accepted]
            trial_step[pending] *= 0.5
        # np.linalg.norm(matrix) in the scalar solver flattens before the dot.
        delta = (candidate - current).reshape(len(active), -1)
        flat_current = current.reshape(len(active), -1)
        norm_delta = np.sqrt((delta[:, None, :] @ delta[:, :, None])[:, 0, 0])
        norm_current = np.sqrt((flat_current[:, None, :] @ flat_current[:, :, None])[:, 0, 0])
        relative_change = norm_delta / np.maximum(1.0, norm_current)
        matrix[active] = candidate
        step[active] = trial_step * 1.05
        smooth_value[active] = _loss_batch(candidate, matrices, targets[active])
        active = active[~(relative_change < 1e-5)]
    return matrix


def _principal_factors(matrices):
    values, vectors = np.linalg.eigh(_symmetrize_batch(matrices))
    # Match argmax's first-index rule even for tied largest eigenvalues.
    indices = np.argmax(values, axis=1)
    rows = np.arange(len(matrices))
    selected_values = values[rows, indices]
    tau = np.zeros((len(matrices), matrices.shape[1]))
    positive = selected_values > 0
    tau[positive] = (np.sqrt(selected_values[positive])[:, None]
                     * vectors[rows[positive], :, indices[positive]])
    for row in range(len(tau)):
        anchor = np.argmax(np.abs(tau[row]))
        if tau[row, anchor] < 0:
            tau[row] *= -1
    return tau


def _refine_nls(initial, residual_function, jacobian, rng, scale, n_starts, max_nfev):
    """Refine the spectral estimate and retain the least-cost numerical solution."""
    starts = [initial]
    while len(starts) < n_starts:
        starts.append(initial + scale * rng.normal(size=len(initial)))
    fits = (
        least_squares(residual_function, start, jac=jacobian, method='lm', max_nfev=max_nfev)
        for start in starts
    )
    best = min(fits, key=lambda fit: fit.cost)
    return _canonicalize_global_sign(best.x)


def fit_rc_from_moments(
    targets: np.ndarray,
    matrices: np.ndarray,
    *,
    lambda_trace: float,
    convex_max_iters: int,
    refine_nls: bool,
    nls_ridge: float,
    n_starts: int,
    max_nfev: int,
    random_state: int | None,
    row_offset: int,
    psd_backend: str = 'scalar',
) -> np.ndarray:
    """Solve independent spectral moment problems for one block of units."""
    if psd_backend == 'batch':
        tau = _principal_factors(optimize_psd_batch(
            targets, matrices, penalty=lambda_trace, max_iters=convex_max_iters,
        ))
    elif psd_backend == 'scalar':
        tau = np.zeros((len(targets), matrices.shape[1]))
    else:
        raise ValueError('psd_backend must be scalar or batch')
    for local_row, target in enumerate(targets):
        def loss(matrix):
            error = np.einsum('jab,ab->j', matrices, matrix) - target
            return np.sum(error ** 2)

        def gradient(matrix):
            error = np.einsum('jab,ab->j', matrices, matrix) - target
            return 2 * np.tensordot(error, matrices, axes=(0, 0))

        if psd_backend == 'scalar':
            tau[local_row] = _principal_factor(_optimize_psd(
                np.zeros((matrices.shape[1], matrices.shape[2])),
                loss,
                gradient,
                penalty=lambda_trace,
                max_iters=convex_max_iters,
            ))
        if not refine_nls:
            continue

        def residual_function(value):
            error = target - np.einsum(
                'a,jab,b->j', value, matrices, value
            )
            if nls_ridge <= 0:
                return error
            return np.concatenate([
                error, np.sqrt(nls_ridge) * value
            ])

        def jacobian(value):
            jac = -2 * np.einsum('jab,b->ja', matrices, value)
            if nls_ridge <= 0:
                return jac
            return np.vstack([
                jac, np.sqrt(nls_ridge) * np.eye(matrices.shape[1])
            ])

        unit_seed = (
            None
            if random_state is None
            else random_state + row_offset + local_row
        )
        rng = np.random.default_rng(unit_seed)
        tau[local_row] = _refine_nls(
            tau[local_row], residual_function, jacobian, rng, 1.0, n_starts, max_nfev,
        )
    return tau


def _distinct_moments(moments):
    """Exact-byte duplicates in first-occurrence order, with row restoration."""
    rows = np.ascontiguousarray(moments)
    keys = rows.view(np.dtype((np.void, rows.strides[0]))).ravel()
    _, first, inverse = np.unique(keys, return_index=True, return_inverse=True)
    order = np.argsort(first)
    return moments[first[order]], np.argsort(order)[inverse]


@dataclass
class RCMomentFit:
    """Predict unsigned effects on a focal set using its covariates alone."""

    models: list
    matrices: np.ndarray
    seed: int
    n_features: int

    def predict(self, X):
        X = feature_matrix(X, n_features=self.n_features)
        periods = self.matrices.shape[1]
        if len(X) == 0:
            return np.empty((0, periods))
        moments, restore = _distinct_moments(predict_moments(self.models, X))
        # One deterministic start makes identical moment profiles interchangeable.
        tau = fit_rc_from_moments(
            moments, self.matrices, lambda_trace=.001,
            convex_max_iters=30, refine_nls=True, nls_ridge=.01,
            n_starts=1, max_nfev=200, random_state=self.seed,
            row_offset=0, psd_backend='batch',
        )[restore]
        if tau.shape != (len(X), periods) or not np.isfinite(tau).all():
            raise ValueError('RC predictions must be finite with shape (n_eval, T)')
        return tau


def fit_conditional_rc(X, residuals, design: SADDesign, *, seed, gbrt_params):
    """Regress off-diagonal residual products for the conditional RC test."""
    pairs, matrices = rc_moment_matrices(design)
    models = []
    for j, (t, s) in enumerate(pairs):
        target = residuals[:, t - 1] * residuals[:, s - 1]
        if not np.isfinite(target).all():
            raise ValueError('Training moments must be finite')
        model = make_regressor(
            option='nonparametric', random_state=seed + 10_000 + j, gbrt_params=gbrt_params,
        )
        models.append(model.fit(X, target))
    return RCMomentFit(models, matrices, seed, X.shape[1])


def fit_rc(
    X: np.ndarray,
    Y: np.ndarray,
    design: SADDesign,
    *,
    option: str,
    mu_option: str | None = None,
    mu_degree: int = 1,
    basis_degree: int = 1,
    ridge_alpha: float = 0.001,
    moment_ridge_alpha: float | None = None,
    mu_gbrt_params: dict | None = None,
    moment_gbrt_params: dict | None = None,
    mu_learner: str | None = None,
    moment_learner: str | None = None,
    mu_learner_params: dict | None = None,
    moment_learner_params: dict | None = None,
    n_starts: int = 1,
    max_nfev: int = 200,
    random_state: int | None = None,
    lambda_trace: float = 0.01,
    convex_max_iters: int = 200,
    nls_ridge: float = 0.01,
    refine_nls: bool = True,
    n_jobs: int = 1,
    psd_backend: str = 'scalar',
    X_eval: np.ndarray | None = None,
    mu_smoother=None,
    moment_smoother=None,
    deduplicate: bool = False,
) -> RCResult:
    """Fit off-diagonal residual moments and the spectral factor, optionally with NLS.

    Nonparametric fits can additionally estimate effects at X_eval without
    evaluation outcomes. tau_pm_hat and residuals always use the training
    rows; tau_pm_eval holds the optional evaluation predictions. A supplied
    linear smoother takes (X_train, X_predict, stage_ridge_alpha) and returns
    a prediction weight matrix. Nuisance models use training outcomes only.
    """
    X, Y = _validate_panel(X, Y, design)
    if design.T < 3:
        raise ValueError('off-diagonal CATE estimation requires T >= 3')
    if n_starts < 1:
        raise ValueError('n_starts must be positive')
    if max_nfev < 1 or convex_max_iters < 1:
        raise ValueError('optimization iteration limits must be positive')
    if lambda_trace < 0 or nls_ridge < 0:
        raise ValueError('lambda_trace and nls_ridge must be nonnegative')
    if n_jobs == 0:
        raise ValueError('n_jobs must be nonzero')
    if psd_backend not in ('scalar', 'batch'):
        raise ValueError('psd_backend must be scalar or batch')
    if psd_backend == 'batch' and option != 'nonparametric':
        raise ValueError('The batch PSD backend requires nonparametric RC')
    if (X_eval is not None or moment_smoother is not None or deduplicate) and option != 'nonparametric':
        raise ValueError('Evaluation, linear moment smoothers and deduplication require nonparametric RC')
    if deduplicate and n_starts != 1:
        raise ValueError('Deduplication requires one deterministic start')
    if X_eval is not None:
        X_eval = feature_matrix(X_eval, n_features=X.shape[1])

    models, residuals = _fit_residuals(
        X, Y, option=mu_option or option, degree=mu_degree, ridge_alpha=ridge_alpha,
        random_state=random_state, gbrt_params=mu_gbrt_params, learner=mu_learner,
        learner_params=mu_learner_params, smoother=mu_smoother,
    )
    pairs, matrices = rc_moment_matrices(design)
    raw_moments = np.column_stack([
        residuals[:, t - 1] * residuals[:, s - 1]
        for t, s in pairs
    ])

    moment_alpha = ridge_alpha if moment_ridge_alpha is None else moment_ridge_alpha
    if option == 'nonparametric':
        moments = _fit_targets(
            X, raw_moments, option=option, degree=1, ridge_alpha=moment_alpha,
            random_state=None if random_state is None else random_state + 10_000,
            gbrt_params=moment_gbrt_params or MOMENT_GBRT_PARAMS,
            learner=moment_learner,
            learner_params=moment_learner_params,
            smoother=moment_smoother,
            X_eval=X_eval,
        )
        if deduplicate:
            moments, restore = _distinct_moments(moments)
        solve = partial(
            fit_rc_from_moments, matrices=matrices, lambda_trace=lambda_trace,
            convex_max_iters=convex_max_iters, refine_nls=refine_nls, nls_ridge=nls_ridge,
            n_starts=n_starts, max_nfev=max_nfev, random_state=random_state, psd_backend=psd_backend,
        )
        if n_jobs == 1 or len(moments) < 2:
            tau = solve(moments, row_offset=0)
        else:
            from joblib import Parallel, delayed, effective_n_jobs

            n_batches = min(len(moments), 4 * effective_n_jobs(n_jobs))
            batches = np.array_split(np.arange(len(moments)), n_batches)
            pieces = Parallel(n_jobs=n_jobs, backend='loky', verbose=5)(
                delayed(solve)(moments[batch], row_offset=int(batch[0])) for batch in batches
            )
            tau = np.vstack(pieces)
        if deduplicate:
            tau = tau[restore]
        evaluation = None if X_eval is None else tau[len(X):]
        return RCResult(models, tau[:len(X)], residuals, tau_pm_eval=evaluation)

    if option != 'parametric':
        raise ValueError(f'Unknown regression option: {option}')

    tau = _fit_parametric_rc(
        X, raw_moments, matrices, design.T, basis_degree=basis_degree, moment_alpha=moment_alpha,
        random_state=random_state, lambda_trace=lambda_trace, convex_max_iters=convex_max_iters,
        refine_nls=refine_nls, nls_ridge=nls_ridge, n_starts=n_starts, max_nfev=max_nfev,
    )
    return RCResult(models, tau, residuals)


def _fit_parametric_rc(X, raw_moments, matrices, periods, *, basis_degree, moment_alpha, random_state,
                       lambda_trace, convex_max_iters, refine_nls, nls_ridge, n_starts, max_nfev):
    """Fit one coefficient matrix across units, with tau(x) = Beta phi(x)."""
    rng = np.random.default_rng(random_state)
    basis = PolynomialFeatures(
        degree=basis_degree, include_bias=True
    ).fit_transform(X)
    N, p = basis.shape
    dimension = p * periods
    gram = basis.T @ basis + moment_alpha * np.eye(p)
    moments = basis @ np.linalg.solve(gram, basis.T @ raw_moments)
    outer_basis = np.einsum('ni,nj->nij', basis, basis)

    def predict_from_lift(matrix):
        tensor = matrix.reshape(periods, p, periods, p)
        covariance = np.einsum(
            'ni,aibj,nj->nab', basis, tensor, basis
        )
        return np.einsum('nab,jab->nj', covariance, matrices)

    def lifted_loss(matrix):
        error = predict_from_lift(matrix) - moments
        return np.sum(error ** 2)

    def lifted_gradient(matrix):
        error = predict_from_lift(matrix) - moments
        weighted = np.tensordot(error, matrices, axes=(1, 0))
        return (
            2 * np.einsum('nab,nij->aibj', weighted, outer_basis)
        ).reshape(dimension, dimension)

    initial = rng.normal(0, 0.01, dimension)
    beta = _principal_factor(_optimize_psd(
        np.outer(initial, initial),
        lifted_loss,
        lifted_gradient,
        penalty=lambda_trace,
        max_iters=convex_max_iters,
    ))
    if not refine_nls:
        tau = basis @ beta.reshape(periods, p).T
        return tau

    scale = N ** -0.5

    def residual_function(value):
        tau = basis @ value.reshape(periods, p).T
        error = (
            moments
            - np.einsum('na,jab,nb->nj', tau, matrices, tau)
        ).reshape(-1, order='F')
        if nls_ridge <= 0:
            return error
        return np.concatenate([error, np.sqrt(nls_ridge) * value])

    def jacobian(value):
        tau = basis @ value.reshape(periods, p).T
        derivative = 2 * np.einsum('jab,nb->nja', matrices, tau)
        jac = np.zeros((N * len(matrices), dimension))
        for j in range(len(matrices)):
            for a in range(periods):
                jac[j * N: (j + 1) * N, a * p: (a + 1) * p] = (
                    -derivative[:, j, a, None] * basis
                )
        if nls_ridge <= 0:
            return jac
        return np.vstack([
            jac, np.sqrt(nls_ridge) * np.eye(dimension)
        ])

    beta = _refine_nls(beta, residual_function, jacobian, rng, scale, n_starts, max_nfev)
    tau = basis @ beta.reshape(periods, p).T
    return tau
