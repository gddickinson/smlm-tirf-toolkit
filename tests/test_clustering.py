"""Ripley's functions, pair correlation and DBSCAN against simulated point patterns."""
import numpy as np
import pytest

from smlmkit.core_cluster import (csr_envelope, dbscan_clusters, fit_pc_measured, pair_correlation, ripley)
from smlmkit.tools.clustering import _demo_dbscan, _demo_pc, _demo_ripley, thomas_H


def test_csr_inside_envelope():
    rng = np.random.default_rng(3)
    box = (0, 0, 5000, 5000)
    xy = rng.uniform(0, 5000, (800, 2))
    r = np.linspace(20, 400, 20)
    _, _, H = ripley(xy, r, box)
    lo, hi, _ = csr_envelope(800, box, r, 39, seed=4)
    assert np.mean((H >= lo - 1) & (H <= hi + 1)) > 0.85
    assert np.max(np.abs(H)) < 15


def test_edge_correction_removes_bias():
    rng = np.random.default_rng(1)
    xy = rng.uniform(0, 2000, (600, 2))
    r = np.array([300.0, 500.0])
    _, _, h_corr = ripley(xy, r, (0, 0, 2000, 2000), "translation")
    _, _, h_none = ripley(xy, r, (0, 0, 2000, 2000), "none")
    assert np.all(h_none < -15) and np.all(np.abs(h_corr) < 15)


def test_ripley_matches_thomas_theory():
    d = _demo_ripley()
    r = np.linspace(10, 300, 30)
    _, _, H = ripley(d["locs"][["x", "y"]].to_numpy(), r, (0, 0, 6400, 6400))
    th = thomas_H(r, d["lab"], np.hypot(40, 8), 6400 ** 2)
    assert np.max(np.abs(H - th)) < 20


def test_pair_correlation_csr_is_one():
    rng = np.random.default_rng(2)
    xy = rng.uniform(0, 4000, (1500, 2))
    _, g = pair_correlation(xy, np.arange(0, 300, 20), (0, 0, 4000, 4000))
    assert abs(np.mean(g[2:]) - 1) < 0.1


def test_pair_correlation_recovers_overcounting():
    d = _demo_pc()
    df = d["locs"]
    xy = df[["x", "y"]].to_numpy()
    box = (xy[:, 0].min(), xy[:, 1].min(), xy[:, 0].max(), xy[:, 1].max())
    r, g = pair_correlation(xy, np.arange(0, 405, 5), box)
    dens = len(xy) / ((box[2] - box[0]) * (box[3] - box[1]))
    f = fit_pc_measured(r, g, dens, df["precision"])
    assert abs(f["m_repeats"] / d["m_true"] - 1) < 0.15
    assert f["A_p"] > 5  # real clustering detected


def test_dbscan_recovers_clusters():
    from sklearn.metrics import adjusted_rand_score
    d = _demo_dbscan()
    lab, tab = dbscan_clusters(d["locs"][["x", "y"]].to_numpy(), 50, 12)
    assert adjusted_rand_score(d["locs"]["cluster_true"], lab) > 0.7
    assert 25 <= len(tab) <= 45


def test_dbscan_empty_and_ripley_too_few():
    lab, tab = dbscan_clusters(np.zeros((0, 2)))
    assert len(lab) == 0 and len(tab) == 0
    with pytest.raises(ValueError):
        ripley(np.zeros((1, 2)), [10.0])
