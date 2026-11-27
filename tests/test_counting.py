"""Photobleaching step counting, binomial subunit fits and qPAINT against simulated ground truth."""
import numpy as np
import pytest

from smlmkit import core_bleach as cb
from smlmkit import synth_count
from smlmkit.core_cluster import dbscan_clusters
from smlmkit.core_qpaint import dark_times, events, mean_dark_time, qpaint_groups


def test_step_counting_accuracy():
    tr, nd, _ = synth_count.bleach_traces(200, 4, 0.7, n_frames=500, bleach_frames=100, seed=5)
    res, unit = cb.analyse_traces(tr)
    counts = np.array([r["n_dyes"] for r in res])
    assert abs(unit - 100) < 5
    assert np.mean(counts == nd) > 0.9


def test_no_steps_in_flat_noise():
    rng = np.random.default_rng(0)
    found = [len(cb.find_steps(rng.normal(100, 10, 400), penalty=2)) for _ in range(30)]
    assert np.mean(found) < 0.2


def test_chung_kennedy_preserves_edge():
    x = np.r_[np.full(100, 200.0), np.full(100, 100.0)] + np.random.default_rng(1).normal(0, 10, 200)
    y = cb.chung_kennedy(x)
    assert y[95:100].mean() - y[100:105].mean() > 70  # the edge stays sharp
    assert np.std(y[20:80]) < 0.6 * np.std(x[20:80])  # the plateaus are smoothed


@pytest.mark.parametrize("n,p", [(4, 0.7), (3, 0.8), (2, 0.6)])
def test_binomial_recovers_n_and_p(n, p):
    rng = np.random.default_rng(n)
    k = rng.binomial(n, p, 3000)
    fit = cb.fit_binomial(k[k > 0])
    assert fit["n"] == n and abs(fit["p"] - p) < 0.03
    assert fit["p_ci"][0] <= p <= fit["p_ci"][1] + 0.01


def test_robust_binomial_ignores_outliers():
    rng = np.random.default_rng(9)
    k = rng.binomial(4, 0.7, 400)
    k = np.r_[k[k > 0], [6, 7]]  # two spurious traces
    assert cb.fit_binomial(k, robust=True)["n"] == 4
    assert cb.fit_binomial(k, robust=False)["n"] >= 7


def test_binomial_needs_data():
    with pytest.raises(ValueError):
        cb.fit_binomial([1, 2])


def test_dark_times_and_events():
    frames = [0, 1, 2, 10, 11, 30]
    assert events(frames, 1) == [(0, 2), (10, 11), (30, 30)]
    assert list(dark_times(frames, 1)) == [7, 18]
    rng = np.random.default_rng(0)
    assert abs(mean_dark_time(rng.exponential(100, 500)) / 100 - 1) < 0.1


def test_qpaint_counts_sites():
    locs, truth = synth_count.paint_clusters(counts=(1, 3, 6), per_count=10, n_frames=40000, seed=2)
    lab, _ = dbscan_clusters(locs[["x", "y"]].to_numpy(), 40, 5)
    g = qpaint_groups(locs, lab, 2000.0)
    maj = locs.groupby(lab)["group"].agg(lambda v: v.mode()[0])
    true = np.array([truth["n_sites"].iloc[maj[k]] for k in g["group"]])
    assert len(g) == 30
    assert np.mean(np.abs(g["n_est"] - true) / true) < 0.25
    for n in (1, 3, 6):
        assert abs(np.mean(g["n_est"][true == n]) / n - 1) < 0.2
