"""The package must behave like scikit-learn, and fail with a clear message on bad input."""
import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as sk
from sklearn.datasets import load_digits, load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, cross_val_score

import swf1
from swf1 import (
    effective_test_size, similarity_weights, sw_accuracy_score, sw_f1_score, sw_precision_score, sw_recall_score,
)
from swf1 import _weights

PAIRS = [(sw_f1_score, sk.f1_score), (sw_precision_score, sk.precision_score), (sw_recall_score, sk.recall_score)]


def data(n=200, classes=3, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.integers(0, classes, n)
    return rng.normal(size=(n, 4)), y, np.where(rng.random(n) < 0.3, rng.integers(0, classes, n), y)


# ---------------------------------------------------------------- agreement with scikit-learn
@pytest.mark.parametrize("ours, theirs", PAIRS)
@pytest.mark.parametrize("average", ["macro", "micro", "weighted", None])
def test_equal_weights_give_scikit_learn_scores(ours, theirs, average):
    _, y, p = data()
    np.testing.assert_allclose(ours(y, p, weights=np.ones(len(y)), average=average), theirs(y, p, average=average))
    np.testing.assert_allclose(ours(y, p, weights=np.full(len(y), 0.3), average=average), theirs(y, p, average=average))


@pytest.mark.parametrize("ours, theirs", PAIRS)
def test_distinct_items_give_scikit_learn_scores(ours, theirs):
    _, y, p = data(classes=2)
    X = np.random.default_rng(0).normal(size=(len(y), 50))  # no two items look alike
    assert ours(y, p, X=X) == pytest.approx(theirs(y, p), abs=1e-9)
    assert sw_accuracy_score(y, p, X=X) == pytest.approx(sk.accuracy_score(y, p), abs=1e-9)


@pytest.mark.parametrize("ours, theirs", PAIRS)
def test_exact_copies_do_not_change_the_score(ours, theirs):
    X, y, p = data(classes=2)
    right = np.repeat(np.flatnonzero((y == p) & (y == 1))[:10], 20)  # pad with items the model gets right
    Xp, yp, pp = np.vstack([X, X[right]]), np.r_[y, y[right]], np.r_[p, p[right]]
    assert theirs(yp, pp) - theirs(y, p) > 0.05
    assert ours(yp, pp, X=Xp) == pytest.approx(ours(y, p, X=X), abs=0.01)


def test_text_labels_and_lists():
    X, y, p = data(classes=2)
    names = np.array(["ham", "spam"])
    expected = sw_f1_score(y, p, X=X)
    assert sw_f1_score(names[y], names[p], X=X, pos_label="spam") == expected
    assert sw_f1_score(y.tolist(), p.tolist(), X=X.tolist()) == expected


def test_single_class_and_no_positive_prediction():
    X, _, _ = data(n=20)
    ones, zeros = np.ones(20, int), np.zeros(20, int)
    assert sw_f1_score(ones, ones, X=X) == 1.0
    assert sw_f1_score(ones, zeros, X=X, zero_division=0) == 0.0
    with pytest.warns(sk._classification.UndefinedMetricWarning):
        assert sw_precision_score(ones, zeros, X=X) == 0.0


def test_order_of_items_does_not_matter():
    X, y, p = data()
    s = np.random.default_rng(1).permutation(len(y))
    np.testing.assert_allclose(similarity_weights(X[s], width=0.4), similarity_weights(X, width=0.4)[s])


# ---------------------------------------------------------------- use inside scikit-learn tools
def test_cross_validation_and_grid_search():
    X, y = load_iris(return_X_y=True)

    def scorer(model, X, y):
        return sw_f1_score(y, model.predict(X), X=X, average="macro")

    assert (cross_val_score(LogisticRegression(max_iter=1000), X, y, scoring=scorer) > 0.8).all()
    search = GridSearchCV(LogisticRegression(max_iter=1000), {"fit_intercept": [True, False]}, scoring=scorer).fit(X, y)
    assert search.best_score_ > 0.8


def test_weights_work_in_other_scikit_learn_metrics():
    X, y, p = data()
    w = similarity_weights(X, width=0.4)
    assert "macro avg" in sk.classification_report(y, p, sample_weight=w)
    assert sk.confusion_matrix(y, p, sample_weight=w).sum() == pytest.approx(w.sum())


# ---------------------------------------------------------------- input types
@pytest.mark.parametrize("dtype", [np.float32, np.float64, np.int64, np.uint8, bool])
def test_number_types(dtype):
    X, _ = load_digits(return_X_y=True)
    X = (X > 7) if dtype is bool else X
    np.testing.assert_allclose(similarity_weights(X.astype(dtype)), similarity_weights(X.astype(float)), rtol=1e-5)


def test_dataframe():
    X, y, p = data()
    frame = pd.DataFrame(X, columns=list("abcd"), index=np.arange(len(X))[::-1])
    np.testing.assert_array_equal(similarity_weights(frame), similarity_weights(X))
    np.testing.assert_array_equal(similarity_weights(frame, X_train=frame), similarity_weights(X))
    with pytest.raises(ValueError, match="same columns"):
        similarity_weights(frame, X_train=frame[list("dcba")])


@pytest.mark.parametrize("seed", range(20))
def test_memory_layout_does_not_change_a_single_digit(seed):  # rounding noise can decide ties between models
    X = np.random.default_rng(seed).normal(size=(200, 4)) * [1, 10, 0.1, 3] + [0, 5, -2, 100]
    frame = pd.DataFrame({c: X[:, i] for i, c in enumerate("abcd")})
    w = similarity_weights(X, width=0.4)
    np.testing.assert_array_equal(similarity_weights(np.asfortranarray(X), width=0.4), w)
    np.testing.assert_array_equal(similarity_weights(frame, width=0.4), w)
    np.testing.assert_array_equal(
        similarity_weights(frame, X_train=frame[:150], width=0.4), similarity_weights(X, X_train=X[:150], width=0.4)
    )


def test_input_is_not_changed():
    X, y, p = data()
    before = X.copy()
    for kind in ("tabular", "embedding"):
        similarity_weights(X, kind=kind)
        similarity_weights(X, kind=kind, scale=False)
    np.testing.assert_array_equal(X, before)


def test_constant_feature_and_far_away_coordinates():
    X, _, _ = data()
    np.testing.assert_allclose(similarity_weights(np.c_[X, np.full(len(X), 7.0)], width=0.4), similarity_weights(X, width=0.4))
    np.testing.assert_allclose(
        similarity_weights(X + 1e6, width=0.4, scale=False), similarity_weights(X, width=0.4, scale=False), rtol=1e-6
    )


# ---------------------------------------------------------------- small, repeated and large test sets
def test_very_small_test_sets():
    assert similarity_weights([[1.0, 2.0]]).tolist() == [1.0]
    np.testing.assert_allclose(similarity_weights([[0.0], [1.0]]), [1, 1])
    np.testing.assert_allclose(similarity_weights([[3.0], [3.0]]), [0.5, 0.5])


def test_all_items_identical():
    w = similarity_weights(np.ones((50, 3)))
    np.testing.assert_allclose(w, 1 / 50)
    assert w.sum() == pytest.approx(1)


def test_mostly_identical_items_give_a_warning_and_usable_weights():
    X = np.vstack([np.zeros((80, 3)), np.random.default_rng(0).normal(size=(20, 3))])
    with pytest.warns(UserWarning, match="identical"):
        w = similarity_weights(X)
    assert np.isfinite(w).all()
    assert w[:80].sum() == pytest.approx(1, abs=1e-6)  # the 80 copies share one vote
    np.testing.assert_allclose(w[80:], 1, atol=0.05)


def test_block_size_does_not_matter(monkeypatch):
    X, _ = load_digits(return_X_y=True)
    whole = similarity_weights(X, width=0.2)
    monkeypatch.setattr(_weights, "_BLOCK_CELLS", 100_000)
    np.testing.assert_allclose(similarity_weights(X, width=0.2), whole, rtol=1e-12)


def test_sampled_median_is_close_to_the_exact_one(monkeypatch):
    X, _ = load_digits(return_X_y=True)
    exact = _weights._median_distance(X)
    monkeypatch.setattr(_weights, "_EXACT_MEDIAN_MAX", 100)
    assert _weights._median_distance(X) == pytest.approx(exact, rel=0.01)
    np.testing.assert_array_equal(similarity_weights(X), similarity_weights(X))  # fixed seed


# ---------------------------------------------------------------- clear errors
def test_errors():
    X, y, p = data(classes=2)
    with pytest.raises(TypeError, match="Pass either X"):
        sw_f1_score(y, p)
    with pytest.raises(TypeError, match="Pass either X"):
        sw_f1_score(y, p, X=X, weights=np.ones(len(y)))
    with pytest.raises(TypeError, match="no effect"):
        sw_f1_score(y, p, weights=np.ones(len(y)), width=0.1)
    with pytest.raises(ValueError, match="inconsistent numbers of samples"):
        sw_f1_score(y, p, X=X[:-1])
    with pytest.raises(ValueError, match="values for"):
        sw_f1_score(y, p, weights=np.ones(len(y) - 1))
    for bad in (np.zeros(len(y)), -np.ones(len(y)), np.full(len(y), np.nan)):
        with pytest.raises(ValueError, match="finite, non-negative"):
            sw_f1_score(y, p, weights=bad)
    with pytest.raises(ValueError, match="non-empty"):
        effective_test_size([])


def test_errors_in_weights():
    X, _, _ = data()
    holes = X.copy()
    holes[3, 1] = np.nan
    with pytest.raises(ValueError, match="Fill missing values first"):
        similarity_weights(holes)
    with pytest.raises(ValueError, match="Encode text and category columns"):
        similarity_weights(pd.DataFrame({"age": [30, 40], "city": ["Puebla", "Oaxaca"]}))
    with pytest.raises(ValueError, match="kind must be"):
        similarity_weights(X, kind="image")
    for bad in (0, -1, np.nan, np.inf, "wide"):
        with pytest.raises((ValueError, TypeError)):
            similarity_weights(X, width=bad)
    with pytest.raises(ValueError, match="either width or sigma"):
        similarity_weights(X, width=0.1, sigma=1)
    with pytest.raises(ValueError, match="X_train is only used"):
        similarity_weights(X, kind="embedding", X_train=X)
    with pytest.raises(ValueError, match="features"):
        similarity_weights(X, X_train=X[:, :2])
    with pytest.raises(ValueError):
        similarity_weights(X[:, 0])
    with pytest.raises(ValueError, match="square"):
        similarity_weights(X, kind="precomputed")
    with pytest.raises(ValueError, match="ones on the diagonal"):
        similarity_weights(np.zeros((3, 3)), kind="precomputed")
    with pytest.raises(ValueError, match="no effect"):
        similarity_weights(np.eye(3), kind="precomputed", width=0.1)


def test_public_names_and_documentation():
    from importlib.metadata import version

    assert swf1.__version__ == version("swf1")
    for name in swf1.__all__:
        assert getattr(swf1, name).__doc__
