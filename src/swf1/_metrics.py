"""scikit-learn metrics with similarity weights."""

from __future__ import annotations

from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.utils import check_consistent_length

from ._weights import _check_weights, similarity_weights

_SHARED = """
    Parameters
    ----------
    y_true, y_pred : array-like of shape (n_items,)
        True and predicted labels, as in scikit-learn.
    X : array-like of shape (n_items, n_features)
        Features or embeddings of the test items, in the order of ``y_true``.
    weights : array-like of shape (n_items,), optional
        Output of :func:`similarity_weights`, in place of ``X``. Computing the weights
        once is faster when several models are scored on one test set.
    kind, width, X_train
        How similarity is measured; see :func:`similarity_weights`.
"""
_AVERAGED = """    labels, pos_label, average, zero_division
        Same meaning as in ``sklearn.metrics.{name}``.
"""


def _document(summary, averaged=None):
    def decorate(func):
        func.__doc__ = summary + "\n" + _SHARED + (_AVERAGED.format(name=averaged) if averaged else "")
        return func

    return decorate


def _weights(y_true, X, weights, kind, width, X_train):
    if (X is None) == (weights is None):
        raise TypeError(
            "Pass either X (the features or embeddings of the test items) or weights "
            "(the output of similarity_weights), and only one of them."
        )
    if X is not None:
        check_consistent_length(y_true, X)
        return similarity_weights(X, kind=kind, width=width, X_train=X_train)
    if width is not None or X_train is not None:
        raise TypeError("width and X_train have no effect when weights are given.")
    return _check_weights(weights, len(y_true))


@_document("Similarity Weighted F1: F1 in which near-copies in the test set share one vote.", "f1_score")
def sw_f1_score(
    y_true, y_pred, *, X=None, weights=None, kind="tabular", width=None, X_train=None,
    labels=None, pos_label=1, average="binary", zero_division="warn",
):
    w = _weights(y_true, X, weights, kind, width, X_train)
    return f1_score(
        y_true, y_pred, labels=labels, pos_label=pos_label, average=average, sample_weight=w, zero_division=zero_division
    )


@_document("Similarity weighted precision (SW-P).", "precision_score")
def sw_precision_score(
    y_true, y_pred, *, X=None, weights=None, kind="tabular", width=None, X_train=None,
    labels=None, pos_label=1, average="binary", zero_division="warn",
):
    w = _weights(y_true, X, weights, kind, width, X_train)
    return precision_score(
        y_true, y_pred, labels=labels, pos_label=pos_label, average=average, sample_weight=w, zero_division=zero_division
    )


@_document("Similarity weighted recall (SW-R).", "recall_score")
def sw_recall_score(
    y_true, y_pred, *, X=None, weights=None, kind="tabular", width=None, X_train=None,
    labels=None, pos_label=1, average="binary", zero_division="warn",
):
    w = _weights(y_true, X, weights, kind, width, X_train)
    return recall_score(
        y_true, y_pred, labels=labels, pos_label=pos_label, average=average, sample_weight=w, zero_division=zero_division
    )


@_document("SW-accuracy: the weighted share of correct answers.")
def sw_accuracy_score(y_true, y_pred, *, X=None, weights=None, kind="tabular", width=None, X_train=None):
    w = _weights(y_true, X, weights, kind, width, X_train)
    return accuracy_score(y_true, y_pred, sample_weight=w)
