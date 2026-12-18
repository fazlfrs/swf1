"""The package must give the numbers of the paper."""
import numpy as np
import pytest
import reference as ref
from sklearn.datasets import load_breast_cancer, load_digits, load_wine
from sklearn.metrics import balanced_accuracy_score
from sklearn.preprocessing import StandardScaler, normalize

from swf1 import (
    effective_test_size, similarity_weights, sw_accuracy_score, sw_f1_score, sw_precision_score, sw_recall_score,
)

ALL = {"acc": sw_accuracy_score, "p": sw_precision_score, "r": sw_recall_score, "f1": sw_f1_score}


def package(y, p, w):
    return {k: f(y, p, weights=w) for k, f in ALL.items()}


# ---------------------------------------------------------------- Figure 1: six objects, absolute width of 60 units
SHAPES = np.array([[410, 130], [500, 290], [370, 170], [140, 120], [280, 230], [180, 160]], float)
TRUE, PRED = np.array([1, 1, 1, 0, 0, 0]), np.array([1, 0, 1, 0, 1, 0])
OFFSETS = np.array([[-24, -20], [24, -20], [-22, 22], [22, 22]], float)


def figure1(copied=None):
    X, y, p = SHAPES, TRUE, PRED
    if copied is not None:
        X, y, p = np.vstack([X, X[copied] + OFFSETS]), np.r_[y, [y[copied]] * 4], np.r_[p, [p[copied]] * 4]
    return y, p, similarity_weights(X, sigma=60, scale=False)


def test_figure1_weights():
    assert figure1()[2].round(2).tolist() == [0.60, 0.98, 0.54, 0.60, 0.74, 0.56]


@pytest.mark.parametrize("copied, f1, sw_f1", [(None, 0.67, 0.57), (0, 0.86, 0.62), (1, 0.40, 0.53)])
def test_figure1_scores(copied, f1, sw_f1):
    y, p, w = figure1(copied)
    assert round(sw_f1_score(y, p, weights=np.ones(len(y))), 2) == f1
    assert round(sw_f1_score(y, p, weights=w), 2) == sw_f1


def test_figure1_copies_hold_about_one_vote():
    w = figure1(0)[2]
    assert round(w[[0, 6, 7, 8, 9]].sum(), 2) == 1.06


# ---------------------------------------------------------------- same numbers as the experiment code
@pytest.mark.parametrize("load", [load_breast_cancer, load_wine, load_digits])
@pytest.mark.parametrize("width", [0.02, 0.2, 0.4, 1.0])
def test_tabular_matches_experiment_code(load, width):
    X, y = load(return_X_y=True)
    Z = StandardScaler().fit_transform(X)
    np.testing.assert_allclose(similarity_weights(X, width=width), ref.sw_weights(Z, width), rtol=1e-8)


def test_embedding_matches_experiment_code():
    X, _ = load_digits(return_X_y=True)
    np.testing.assert_allclose(similarity_weights(X, kind="embedding"), ref.sw_weights(normalize(X), 0.2), rtol=1e-8)


def test_training_statistics_match_experiment_code():
    X, _ = load_breast_cancer(return_X_y=True)
    train, test = X[::2], X[1::2]
    train = train * np.linspace(0.5, 3, train.shape[1])  # clearly different from the test statistics
    Z = (test - train.mean(0)) / (train.std(0) + 1e-12)
    w = similarity_weights(test, X_train=train, width=0.4)
    np.testing.assert_allclose(w, ref.sw_weights(Z, 0.4), rtol=1e-8)
    assert not np.allclose(w, similarity_weights(test, width=0.4), rtol=0.01)


@pytest.mark.parametrize("seed", range(10))
def test_scores_match_experiment_code(seed):
    rng = np.random.default_rng(seed)
    X, y = load_breast_cancer(return_X_y=True)
    rows = rng.choice(len(y), 300)  # drawn with replacement, so with exact duplicates
    X, y = X[rows], y[rows]
    p = np.where(rng.random(len(y)) < 0.15, 1 - y, y)
    w = similarity_weights(X)
    old = ref.scores(y, p, ref.sw_weights(StandardScaler().fit_transform(X), 0.02))
    for k, f in ALL.items():
        assert f(y, p, weights=w) == pytest.approx(old[k], abs=1e-9)
        assert f(y, p, X=X) == pytest.approx(old[k], abs=1e-9)
    assert effective_test_size(w) == pytest.approx(ref.n_eff(w))


# ---------------------------------------------------------------- the 18 property checks of experiment E0
@pytest.fixture
def toy():
    rng = np.random.default_rng(0)
    n = 60
    X = rng.normal(size=(n, 2))
    y = (X[:, 0] + 0.5 * rng.normal(size=n) > 0).astype(int)
    p = (X[:, 0] + X[:, 1] * 0.8 > 0).astype(int)
    return X, y, p, rng.integers(0, 4, n)


def test_identity_similarity_gives_usual_scores(toy):
    X, y, p, _ = toy
    assert package(y, p, similarity_weights(np.eye(len(y)), kind="precomputed")) == pytest.approx(ref.scores(y, p))


def test_same_class_similarity_gives_balanced_accuracy(toy):
    X, y, p, _ = toy
    w = similarity_weights((y[:, None] == y[None]).astype(float), kind="precomputed")
    assert sw_accuracy_score(y, p, weights=w) == pytest.approx(balanced_accuracy_score(y, p))


def test_same_group_similarity_gives_mean_group_accuracy(toy):
    X, y, p, g = toy
    w = similarity_weights((g[:, None] == g[None]).astype(float), kind="precomputed")
    assert sw_accuracy_score(y, p, weights=w) == pytest.approx(np.mean([np.mean((p == y)[g == k]) for k in np.unique(g)]))


@pytest.mark.parametrize("width", [1e-4, 1e4])
def test_tiny_and_huge_width_give_usual_scores(toy, width):
    X, y, p, _ = toy
    assert package(y, p, similarity_weights(X, width=width)) == pytest.approx(ref.scores(y, p), abs=1e-6)


def test_duplicating_the_whole_test_set_changes_nothing(toy):
    X, y, p, _ = toy
    once = package(y, p, similarity_weights(X, sigma=1.5, scale=False))
    thrice = package(np.tile(y, 3), np.tile(p, 3), similarity_weights(np.tile(X, (3, 1)), sigma=1.5, scale=False))
    assert once == pytest.approx(thrice)


@pytest.mark.parametrize("copies", [1, 5, 50])
@pytest.mark.parametrize("width", [0.02, 1.0])
def test_one_vote_cap(toy, copies, width):
    X = np.vstack([toy[0], np.repeat(toy[0][:1], copies, 0)])
    w = similarity_weights(X, width=width)
    assert w[np.r_[0, 60 : 60 + copies]].sum() <= 1 + 1e-12


@pytest.mark.parametrize("width", [0.1, 0.5, 1, 2, 5])
def test_scores_lie_between_zero_and_one(toy, width):
    X, y, p, _ = toy
    assert all(0 <= v <= 1 for v in package(y, p, similarity_weights(X, width=width)).values())


def test_class_aware_weights_lie_where_expected(toy):  # lambda = 1, 0.5 and 0, through precomputed similarities
    X, y, p, _ = toy
    S, same = ref.gaussian_sim(StandardScaler().fit_transform(X), 0.4), y[:, None] == y[None]
    one, half, zero = (similarity_weights(S * np.where(same, 1.0, lam), kind="precomputed") for lam in (1.0, 0.5, 0.0))
    np.testing.assert_allclose(one, similarity_weights(X, width=0.4))
    np.testing.assert_allclose(zero, 1 / (S * same).sum(1))
    assert (half >= one - 1e-12).all() and (half <= zero + 1e-12).all()


def test_effective_test_size(toy):
    n = len(toy[0])
    assert 1 <= effective_test_size(similarity_weights(toy[0], width=1.0)) <= n
    assert effective_test_size(np.ones(n)) == pytest.approx(n)


def test_every_item_repeated_equally_often():  # the effective size stays at n, the total weight counts distinct items
    w = similarity_weights(np.tile(np.random.default_rng(0).normal(size=(100, 5)), (3, 1)))
    assert effective_test_size(w) == pytest.approx(300, rel=1e-3)
    assert w.sum() == pytest.approx(100, abs=0.5)


def test_effective_test_size_example_of_the_paper():  # 50 copies of one item added to 100 distinct items
    X = np.random.default_rng(0).normal(size=(100, 5))
    w = similarity_weights(np.vstack([X, np.repeat(X[:1], 50, 0)]))
    assert effective_test_size(w) == pytest.approx(100, abs=2)
    assert w.sum() == pytest.approx(100, abs=0.5)
