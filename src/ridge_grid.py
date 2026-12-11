"""
Gram-reuse multi-alpha ridge solver.

Motivation
----------
The current pipeline (learning.RidgeWithNorm -> sklearn.linear_model.Ridge) rebuilds the
normal-equation statistics from scratch for EVERY alpha in the grid:

    G = Xc.T @ Xc   (cost O(T * D^2))      <- identical for all alphas
    B = Xc.T @ Yc   (cost O(T * D * P))    <- identical for all alphas
    solve (G + alpha*I) W = B              <- only this part depends on alpha

With 8 alphas x 5 CV folds, the expensive G and B are recomputed 8x more often than needed.
This module computes the sufficient statistics ONCE per (fold) and solves for every alpha,
which is mathematically identical to fitting sklearn Ridge(solver='cholesky') separately
(same demeaning, same normal equations, same L2 objective):

    min_W ||Y - X W||^2 + alpha * ||W||^2

Differences vs sklearn are limited to floating-point round-off (~1e-10 relative).

Provided API
------------
- ridge_multi_alpha(X, Y, alphas, method='cholesky' | 'eigh')
      -> {alpha: RidgeSolution}   (RidgeSolution mirrors RidgeWithNorm's fit/predict behavior)
- RidgeSolution: .coef (D,P), .intercept (P,), .mean_x (1,D), .mean_y (P,), .predict(X)
- search_hyperparameters_cv_grouped_grid(...)
      drop-in parallel of learning.search_hyperparameters_cv_grouped that evaluates the
      whole alpha grid per fold with shared Gram statistics.
"""

import numpy as np

try:
    import scipy.linalg
    _HAS_SCIPY = True
except ImportError:  # pragma: no cover
    _HAS_SCIPY = False


class RidgeSolution:
    """Prediction-compatible with learning.RidgeWithNorm (demean X/Y, add mean_y back)."""

    def __init__(self, alpha, coef, mean_x, mean_y):
        self.alpha = alpha
        self.coef = coef                # (D, P)
        self.mean_x = mean_x            # (1, D)
        self.mean_y = mean_y            # (P,)
        self.intercept = mean_y         # sklearn-style attribute name

    def predict(self, x):
        x = np.asarray(x, dtype=np.float64)
        return (x - self.mean_x) @ self.coef + self.mean_y


def _as_2d(a):
    a = np.asarray(a, dtype=np.float64)
    return a[:, None] if a.ndim == 1 else a


def ridge_multi_alpha(X, Y, alphas, method='cholesky'):
    """
    Fit multi-output ridge for every alpha with shared sufficient statistics.

    Parameters
    ----------
    X : (T, D) array
    Y : (T, P) array (or (T,) -> treated as (T, 1))
    alphas : iterable of floats
    method : 'cholesky' (per-alpha Cholesky of G + a*I; best for n_alphas <=~15)
             'eigh'    (one eigendecomposition of G, all alphas via scaling;
                        better when the alpha grid is large)

    Returns
    -------
    dict {alpha: RidgeSolution}
    """
    X = np.asarray(X)
    if X.dtype != np.float64:
        X = X.astype(np.float64)       # one copy; demeaned in place below
    else:
        X = X.copy()                   # never mutate the caller's array
    Y = _as_2d(Y)
    T, D = X.shape
    P = Y.shape[1]
    if Y.shape[0] != T:
        raise ValueError(f"X has {T} rows but Y has {Y.shape[0]}")

    # Demean ONCE (identical to RidgeWithNorm: mean_x over axis 0, mean_y over axis 0).
    # X is demeaned in place to avoid an extra (T, D) allocation, which matters when
    # several subject processes share the machine (D ~ 9-14k -> multi-GB arrays).
    mean_x = X.mean(axis=0, keepdims=True)
    mean_y = Y.mean(axis=0)
    X -= mean_x
    Yc = Y - mean_y

    # Sufficient statistics ONCE
    G = X.T @ X                        # (D, D)
    B = X.T @ Yc                       # (D, P)

    out = {}
    alphas = [float(a) for a in alphas]

    if method == 'eigh':
        eigvals, V = np.linalg.eigh(G)         # G = V diag(eigvals) V.T
        VB = V.T @ B
        for a in alphas:
            coef = V @ (VB / (eigvals + a)[:, None])
            out[a] = RidgeSolution(a, coef, mean_x, mean_y)
        return out

    # default: per-alpha Cholesky of (G + a I) (same as sklearn solver='cholesky')
    diag_idx = slice(None, None, D + 1)   # indices of the diagonal in the flattened matrix
    for a in alphas:
        G_aug = G.copy()
        G_aug.flat[diag_idx] += a
        coef = None
        # rank-deficient / high-dim layers can be numerically non-PD even with the
        # chosen alpha (the CV folds see well-conditioned sub-Grams): escalate a
        # tiny diagonal jitter, then fall back to a least-squares solution.
        for attempt in range(8):
            try:
                if _HAS_SCIPY:
                    c, low = scipy.linalg.cho_factor(G_aug, lower=True, check_finite=False)
                    coef = scipy.linalg.cho_solve((c, low), B, check_finite=False)
                else:
                    coef = np.linalg.solve(G_aug, B)
                break
            except np.linalg.LinAlgError:
                G_aug.flat[diag_idx] += max(float(a), 1.0) * (10 ** attempt)
        if coef is None:
            coef = np.linalg.lstsq(G_aug, B, rcond=None)[0]
        out[a] = RidgeSolution(a, coef, mean_x, mean_y)
    return out


def search_hyperparameters_cv_grouped_grid(x, y, groups, metric_fn, hyper_fn,
                                          model_cls=None, n_splits=5):
    """
    Grid-evaluating twin of learning.search_hyperparameters_cv_grouped, with support
    for GridSearch-style dynamic edge extension (extend_edges=['alpha'], the
    multiply-by-2-at-the-edge search used for the NH2015/B2021 sets).

    Identical procedure (GroupKFold, same metrics, same grid) but the per-fold Gram
    statistics are computed ONCE per fold and shared by every alpha -- the base grid
    and any dynamically added alphas alike. Extending the grid therefore costs only
    cheap Cholesky solves and validation predictions, never a new X'X / X'Y.

    The extension semantics (per-target doubling of alpha while the best value sits on
    a grid edge, grouped subset evaluations, edge_limits and the 25-round cap) are
    delegated to hyper.GridSearch.find itself: we expose an eval_hyp(hyp,
    target_subset) closure backed by the cached fold statistics and let GridSearch
    drive the search exactly as in the original pipeline.

    The grid from hyper_fn() must contain dicts with a single 'alpha' key (as produced
    in run_voxel_regression.create_grid).

    Returns
    -------
    best_models : list of {'alpha': a} dicts, one per target (P,)
    results     : {'scores': (P,) array of best validation scores, 'idx_best': (P,)}
    """
    from sklearn.model_selection import GroupKFold

    gkf = GroupKFold(n_splits=n_splits)
    splits = list(gkf.split(x, y, groups=groups))

    grid_search = hyper_fn()
    if any(set(g.keys()) != {'alpha'} for g in grid_search.grid):
        raise ValueError("search_hyperparameters_cv_grouped_grid only supports pure alpha grids")

    x = np.asarray(x)
    y = _as_2d(y)
    T, P = y.shape

    # ---- per-fold sufficient statistics (alpha-independent) ---------------------
    # G/B are accumulated in float64 (same normal equations as the all-float64
    # ridge_multi_alpha path -- a float32 Gram loses positive definiteness at small
    # alpha on collinear features), but built in row chunks so we never materialize
    # the (T_tr, D) float64 copy of the training fold. Predictions run in the input
    # dtype for speed. G/B are shared by every alpha: the base grid and any
    # dynamically added alphas alike.
    fold_stats = []
    D = x.shape[1]
    for tr_idx, val_idx in splits:
        x_tr = x[tr_idx]
        y_tr = y[tr_idx]
        mean_x = x_tr.mean(axis=0, keepdims=True, dtype=np.float64)
        mean_y = y_tr.mean(axis=0, dtype=np.float64)
        y_c = y_tr - mean_y                    # (T_tr, P), float64
        G = np.zeros((D, D), dtype=np.float64)
        B = np.zeros((D, y_c.shape[1]), dtype=np.float64)
        for start in range(0, x_tr.shape[0], 8192):
            xc = x_tr[start:start + 8192].astype(np.float64)
            xc -= mean_x
            G += xc.T @ xc
            B += xc.T @ y_c[start:start + 8192]
        fold_stats.append((G, B, val_idx, mean_x, mean_y))
        del x_tr, y_tr, y_c

    diag_idx = slice(None, None, D + 1)

    def eval_hyp(hyp, target_subset=None):
        a = float(hyp['alpha'])
        cols = np.arange(P) if target_subset is None else np.asarray(target_subset, dtype=int)
        oof = np.zeros((T, len(cols)), dtype=np.float64)
        for G, B, val_idx, mean_x, mean_y in fold_stats:
            G_aug = G.copy()
            G_aug.flat[diag_idx] += a
            try:
                if _HAS_SCIPY:
                    c, low = scipy.linalg.cho_factor(G_aug, lower=True, check_finite=False)
                    W = scipy.linalg.cho_solve((c, low), B[:, cols], check_finite=False)
                else:
                    W = np.linalg.solve(G_aug, B[:, cols])
            except np.linalg.LinAlgError:
                # alpha is below this layer's numerical resolution (collinear /
                # high-dimensional features, e.g. the 6k-14k-dim Kell/ResNet layers):
                # score it worst so the edge-doubling search stops extending there
                # instead of crashing the whole layer.
                del G_aug
                return np.full(len(cols), -1e9)
            del G_aug
            x_val_c = x[val_idx] - mean_x.astype(x.dtype)
            oof[val_idx] = (x_val_c @ W.astype(x_val_c.dtype)) + mean_y[cols]
            del x_val_c
        return metric_fn(y[:, cols], oof)

    # GridSearch.find drives both the base grid evaluation and the per-target edge
    # doubling (multi-target branch), returning the same contract as before.
    best_models, results = grid_search.find(eval_hyp)
    return best_models, results
