"""The functions used for the paper's experiments, copied unchanged from
code/experiments/sw_metrics.py (github.com/fazlfrs/similarity-weighted-f1). Tests compare the package with them."""
import numpy as np


def sq_dists(X):
    X = np.asarray(X, float)
    n2 = (X * X).sum(1)
    with np.errstate(all='ignore'):
        G = X @ X.T
    return np.maximum(n2[:, None] + n2[None, :] - 2 * G, 0.0)


def gaussian_sim(X, mult=1.0):
    D2 = sq_dists(X)
    med = np.median(np.sqrt(D2[np.triu_indices(len(X), 1)]))
    sig = mult * med
    return np.exp(-D2 / (2 * sig * sig))


def weights_from_sim(S):
    return 1.0 / np.asarray(S).sum(1)


def sw_weights(X, mult=1.0):
    return weights_from_sim(gaussian_sim(X, mult))


def n_eff(w):
    w = np.asarray(w, float)
    return w.sum() ** 2 / (w ** 2).sum()


def scores(y, pred, w=None, pos=1):
    y, pred = np.asarray(y), np.asarray(pred)
    w = np.ones(len(y)) if w is None else np.asarray(w, float)
    tp = w[(y == pos) & (pred == pos)].sum()
    fp = w[(y != pos) & (pred == pos)].sum()
    fn = w[(y == pos) & (pred != pos)].sum()
    p = tp / (tp + fp) if tp + fp > 0 else 0.0
    r = tp / (tp + fn) if tp + fn > 0 else 0.0
    f = 2 * p * r / (p + r) if (p + r) > 0 else 0.0
    return dict(acc=float(w[y == pred].sum() / w.sum()), p=float(p), r=float(r), f1=float(f))
