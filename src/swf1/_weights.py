"""Similarity weights: an item and its near-copies share one vote."""

from __future__ import annotations

import warnings

import numpy as np
from sklearn.preprocessing import StandardScaler, normalize
from sklearn.utils import check_array

# Copy widths recommended in the paper, as multiples of the median pairwise distance.
DEFAULT_WIDTH = {"tabular": 0.02, "embedding": 0.2}

_EXACT_MEDIAN_MAX = 5000  # up to this many items the median uses every pair
_SAMPLED_PAIRS = 500_000  # above it, this many random pairs (fixed seed)
_SAME = 1e-12  # relative squared distance below which two rows are the same point
_BLOCK_CELLS = 8_000_000  # similarities held in memory at once (64 MB)


def similarity_weights(X, *, kind="tabular", width=None, sigma=None, scale=True, X_train=None):
    """Weight of each test item: 1 / (its summed similarity to the whole test set).

    An item without look-alikes keeps a weight close to 1. An item and its exact
    copies together never hold more than one vote. The weights depend only on the
    test inputs, so they can be computed once and reused for every model.

    Parameters
    ----------
    X : array-like of shape (n_items, n_features)
        Features or embeddings of the test items, in the order of ``y_true``.
        With ``kind="precomputed"``, the (n_items, n_items) matrix of similarities.
    kind : {"tabular", "embedding", "precomputed"}, default="tabular"
        ``"tabular"`` standardizes each feature. ``"embedding"`` scales each row to
        unit length. Both then use a Gaussian kernel of the Euclidean distance.
        ``"precomputed"`` takes your own similarities, between 0 and 1 with ones on
        the diagonal.
    width : float, optional
        Kernel width as a multiple of the median distance between test items.
        Default: 0.02 for ``"tabular"`` and 0.2 for ``"embedding"``.
    sigma : float, optional
        Kernel width in absolute units, in place of ``width``.
    scale : bool, default=True
        Set to False if ``X`` is already standardized (or of unit length).
    X_train : array-like of shape (n_train, n_features), optional
        Only for ``kind="tabular"``: standardize with the mean and standard deviation
        of the training data, as in the paper. Otherwise those of ``X`` are used.

    Returns
    -------
    weights : ndarray of shape (n_items,)
        Usable as ``sample_weight`` in any scikit-learn metric.
    """
    if kind not in ("tabular", "embedding", "precomputed"):
        raise ValueError(f"kind must be 'tabular', 'embedding' or 'precomputed', got {kind!r}.")
    if X_train is not None and (kind != "tabular" or not scale):
        raise ValueError("X_train is only used with kind='tabular' and scale=True.")
    if kind == "precomputed":
        if width is not None or sigma is not None:
            raise ValueError("width and sigma have no effect with kind='precomputed'.")
        return _weights_from_similarity(X)
    if width is not None and sigma is not None:
        raise ValueError("Give either width or sigma, not both.")
    for name, value in (("width", width), ("sigma", sigma)):
        if value is not None and not (np.isscalar(value) and np.isfinite(value) and value > 0):
            raise ValueError(f"{name} must be a positive number, got {value!r}.")

    Z = _prepare(X, kind, scale, X_train)
    if sigma is None:
        median = _median_distance(Z)
        if median == 0:  # every item is the same point
            return np.full(len(Z), 1.0 / len(Z))
        sigma = (DEFAULT_WIDTH[kind] if width is None else width) * median
    return 1.0 / _row_totals(Z, float(sigma))


def effective_test_size(weights):
    """Number of equally weighted items that the weights are worth (Kish's effective size).

    It lies between 1 and the number of items, and it falls when some items are repeated
    more than others. If every item is repeated equally often, it stays at the number of
    items. ``weights.sum()`` counts the distinct cases in both situations.
    """
    w = _check_weights(weights)
    return float(w.sum() ** 2 / (w**2).sum())


def _check_weights(weights, n=None):
    w = np.asarray(weights, dtype=float)
    if w.ndim != 1 or len(w) == 0:
        raise ValueError(f"weights must be a non-empty one-dimensional array, got shape {w.shape}.")
    if n is not None and len(w) != n:
        raise ValueError(f"weights has {len(w)} values for {n} items.")
    if not np.isfinite(w).all() or (w < 0).any() or w.sum() == 0:
        raise ValueError("weights must be finite, non-negative and not all zero.")
    return w


def _weights_from_similarity(S):
    S = check_array(S, dtype=np.float64, input_name="X")
    if S.shape[0] != S.shape[1]:
        raise ValueError(f"A precomputed similarity matrix must be square, got shape {S.shape}.")
    if S.min() < -1e-9 or S.max() > 1 + 1e-9 or not np.allclose(np.diag(S), 1.0):
        raise ValueError("Precomputed similarities must lie in [0, 1] with ones on the diagonal.")
    return 1.0 / S.sum(axis=1)


def _to_float(A, name):
    try:
        # One memory layout, so that a table and an array with the same values give identical weights.
        return check_array(A, dtype=np.float64, order="C", input_name=name)
    except (ValueError, TypeError) as err:
        text = str(err)
        if "convert" in text and "float" in text:
            hint = "Encode text and category columns as numbers first, or pass your own similarities with kind='precomputed'."
        elif "NaN" in text or "missing" in text:
            hint = "Fill missing values first, in the same way as for your model."
        else:
            raise
        raise ValueError(f"{name}: {text.splitlines()[0]} {hint}") from err


def _prepare(X, kind, scale, X_train):
    if X_train is not None and hasattr(X, "columns") and hasattr(X_train, "columns"):
        if list(X.columns) != list(X_train.columns):
            raise ValueError("X and X_train must have the same columns in the same order.")
    Z = _to_float(X, "X")
    if scale and kind == "tabular":
        reference = Z if X_train is None else _to_float(X_train, "X_train")
        if reference.shape[1] != Z.shape[1]:
            raise ValueError(f"X has {Z.shape[1]} features and X_train has {reference.shape[1]}.")
        Z = StandardScaler().fit(reference).transform(Z)
    elif scale:
        Z = normalize(Z)
    return Z - Z.mean(axis=0)  # distances do not change; the products below stay accurate


def _sq_distances(A, B, a2, b2):
    # Some numpy builds on macOS raise spurious floating-point warnings in matmul.
    with np.errstate(all="ignore"):
        D2 = A @ B.T
    D2 *= -2.0
    norms = a2[:, None] + b2[None, :]
    D2 += norms
    D2[D2 <= _SAME * norms] = 0.0  # rounding must not separate identical rows
    return D2


def _blocks(n):
    step = max(1, _BLOCK_CELLS // n)
    for start in range(0, n, step):
        yield start, min(start + step, n)


def _median_distance(Z):
    n = len(Z)
    if n == 1:
        return 0.0
    if n <= _EXACT_MEDIAN_MAX:
        z2, parts = np.einsum("ij,ij->i", Z, Z), []
        for a, b in _blocks(n):
            D2 = _sq_distances(Z[a:b], Z[a:], z2[a:b], z2[a:])
            parts.append(D2[np.arange(a, n)[None, :] > np.arange(a, b)[:, None]])
        d = np.sqrt(np.concatenate(parts))
    else:
        rng = np.random.default_rng(0)
        i = rng.integers(0, n, _SAMPLED_PAIRS)
        j = rng.integers(0, n - 1, _SAMPLED_PAIRS)
        j += j >= i  # two different items
        d = np.empty(_SAMPLED_PAIRS)
        for a in range(0, _SAMPLED_PAIRS, 10_000):
            diff = Z[i[a : a + 10_000]] - Z[j[a : a + 10_000]]
            d[a : a + 10_000] = np.sqrt(np.einsum("ij,ij->i", diff, diff))
    median = float(np.median(d))
    if median == 0 and d.any():
        warnings.warn(
            "More than half of all pairs of test items are identical, so the median distance is zero. "
            "The width is set from the pairs that differ.",
            UserWarning,
            stacklevel=3,
        )
        median = float(np.median(d[d > 0]))
    return median


def _row_totals(Z, sigma):
    n = len(Z)
    z2, totals = np.einsum("ij,ij->i", Z, Z), np.empty(n)
    for a, b in _blocks(n):
        K = _sq_distances(Z[a:b], Z, z2[a:b], z2)
        K /= -2.0 * sigma * sigma
        with np.errstate(under="ignore"):
            np.exp(K, out=K)
        totals[a:b] = K.sum(axis=1)
    return totals
