import numpy as np
import pytest
from sklearn.tree import DecisionTreeClassifier

from src import data
from src import realign as r
from src.audit import packet_scores
from src.validation import session_bounds


def tree():
    return DecisionTreeClassifier(random_state=42)


def test_closed_bounds():
    j, i, sizes = r.candidate_pairs(np.arange(5), np.array([3, 9]), 1, 3)
    assert (j.tolist(), i.tolist(), sizes.tolist()) == ([0, 0, 0], [0, 1, 2], [3, 0])


def test_unique_assignments_and_stable_ties():
    result = r._assign(np.array([2, 2, 1]), [0, 1, 1], [3, 3, 4], 3)
    assert result.tolist() == [3, 4, -1]


@pytest.mark.parametrize("tau,events", [([], []), ([20], [1])])
def test_no_candidates(tau, events):
    out = r.lara(range(4), np.ones((4, 1)), tau, events, tree)
    assert not out.labels.any()
    assert all(step["kept"] == 0 for step in out.history)


def test_single_class_fold():
    X = np.arange(4)[:, None]
    p = r._cross_fit_proba(tree, X, 4, 2, np.arange(4), np.array([0, 0, 8, 8]))
    assert p.argmax(1).tolist() == [8, 8, 0, 0]
    np.testing.assert_allclose(p.sum(1), 1)


def test_duplicate_rows_stay_out_of_fold():
    class Spy(DecisionTreeClassifier):
        def fit(self, X, y, **kwargs):
            self.seen = set(X[:, 0])
            return super().fit(X, y, **kwargs)

        def predict_proba(self, X):
            assert self.seen.isdisjoint(X[:, 0])
            return super().predict_proba(X)

    r._cross_fit_proba(Spy, np.arange(6)[:, None], 6, 3,
                       np.repeat(np.arange(6), 2), np.tile([0, 1], 6))


@pytest.mark.parametrize("residuals", [[], [0.01, 0.05]])
def test_short_density(residuals):
    cfg = r.LaraConfig(d_max=0.05)
    edges, density = r._lag_density(residuals, cfg)
    assert len(edges) == len(density) + 1
    assert np.all(density > 0)
    assert np.dot(np.diff(edges), density) == pytest.approx(1)


@pytest.mark.parametrize("times,event,folds", [([1, 0], 1, 2), ([0, 1], 9, 2),
                                             ([0, 1], 0, 2), ([0, np.nan], 1, 2),
                                             ([0, 1], 1, 3)])
def test_bad_inputs(times, event, folds):
    with pytest.raises(ValueError):
        r.lara(times, np.zeros((2, 1)), [1], [event], tree, r.LaraConfig(n_cross=folds))


def test_truth_is_diagnostic_only():
    t = np.arange(40)
    y = (t % 4 == 0).astype(int)
    args = (t, y[:, None], t[y == 1] + 0.3, y[y == 1], tree)
    out = r.lara(*args, true_labels=1-y)
    np.testing.assert_array_equal(out.labels, r.lara(*args).labels)
    np.testing.assert_array_equal(out.labels, y)


def test_holdout_partition():
    times, _ = data.load_packets()
    sessions = session_bounds(times)
    assert len(sessions) == 5
    np.testing.assert_array_equal(np.concatenate([np.arange(a, b) for a, b in sessions]),
                                  np.arange(len(times)))


def test_audit_handles_missing_classes():
    cm = np.zeros((9, 9), dtype=int)
    cm[0, :2] = [2, 1]
    assert packet_scores(cm).tolist() == [0.8] + [0.0] * 8
