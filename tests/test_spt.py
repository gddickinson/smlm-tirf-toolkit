"""Linking, MSD, jump distances, HMM and motion classification against simulated trajectories."""
import numpy as np
import pandas as pd
import pytest

from smlmkit import core_hmm as hm
from smlmkit import core_spt as sp
from smlmkit import synth_spt
from smlmkit.core_link import link_scores, link_tracks
from smlmkit.tools.spt import _link_data, _jump_data
from smlmkit.tools.spt_states import _motion_data, classify


def test_linking_precision_recall():
    det, _ = _link_data()
    ids = link_tracks(det["frame"].to_numpy(), det[["x", "y"]].to_numpy(), 0.8, 2)
    s = link_scores(ids, det["true_id"].to_numpy(), det["frame"].to_numpy())
    assert s["precision"] > 0.95 and s["recall"] > 0.95


def test_gap_closing_helps():
    det, _ = _link_data()
    f, xy, t = det["frame"].to_numpy(), det[["x", "y"]].to_numpy(), det["true_id"].to_numpy()
    with_gaps = link_scores(link_tracks(f, xy, 0.8, 2), t, f)["recall"]
    without = link_scores(link_tracks(f, xy, 0.8, 0), t, f)["recall"]
    assert with_gaps > without + 0.02


def test_link_empty():
    assert len(link_tracks(np.zeros(0), np.zeros((0, 2)), 1.0)) == 0


def test_msd_recovers_D_and_sigma():
    df = synth_spt.brownian(100, 100, D=0.5, dt=0.02, sigma=0.03, seed=11)
    m, _, cnt = sp.ensemble_msd(sp.track_arrays(df), 10)
    fit = sp.fit_msd_linear(np.arange(1, 11) * 0.02, m, 4, w=cnt)
    assert abs(fit["D"] / 0.5 - 1) < 0.1
    assert abs(fit["sigma"] / 0.03 - 1) < 0.25


def test_msd_alpha_for_fbm():
    df = synth_spt.fbm(80, 100, D_alpha=0.3, alpha=0.6, dt=0.02, seed=2)
    m, _, _ = sp.ensemble_msd(sp.track_arrays(df), 20)
    fit = sp.fit_msd_anomalous(np.arange(1, 21) * 0.02, m)
    assert abs(fit["alpha"] - 0.6) < 0.1


def test_msd_handles_gaps():
    f = np.array([0, 1, 2, 4, 5])
    xy = np.column_stack([f.astype(float), np.zeros(5)])
    m, c = sp.msd_track(f, xy, 3)
    assert np.allclose(m, [1, 4, 9]) and c[0] == 3


def test_jump_distance_two_populations():
    r = sp.jump_lengths(sp.track_arrays(_jump_data()))
    fits = {k: sp.fit_jumps(r, k, 0.02, 0.02) for k in (1, 2, 3)}
    assert min(fits, key=lambda k: fits[k]["bic"]) == 2
    D, f = fits[2]["D"], fits[2]["frac"]
    assert abs(D[0] / 0.05 - 1) < 0.1 and abs(D[1] / 1.0 - 1) < 0.1
    assert abs(f[0] - 0.4) < 0.03


def test_jump_too_few():
    with pytest.raises(ValueError):
        sp.fit_jumps(np.ones(5), 2)


def test_hmm_recovers_states():
    df = synth_spt.switching(50, 150, seed=3)
    st = hm.steps_by_track(df)
    m = hm.fit_hmm(st, 2, 0.02, 0.02)
    assert abs(m["D"][0] / 0.05 - 1) < 0.15 and abs(m["D"][1] / 0.8 - 1) < 0.1
    assert abs(m["P"][0, 1] - 0.05) < 0.02 and abs(m["P"][1, 0] - 0.1) < 0.03
    acc = [np.mean(hm.viterbi(r, m) == g["state"].to_numpy()[1:])
           for (_, g), r in zip(df.sort_values(["track", "frame"]).groupby("track"), st)]
    assert np.mean(acc) > 0.9
    assert hm.fit_hmm(st, 1, 0.02, 0.02)["bic"] > m["bic"]


def test_hmm_splits_gapped_tracks():
    df = pd.DataFrame({"track": 0, "frame": [0, 1, 2, 5, 6], "x": [0.0, 1, 2, 3, 4], "y": 0.0})
    st = hm.steps_by_track(df)
    assert [len(s) for s in st] == [2, 1]


def test_motion_classification_and_radius():
    df = _motion_data()
    acc, radii = [], []
    for k, (f, xy) in sp.track_arrays(df).items():
        cls = classify(sp.mss_slope(f, xy), 0.3, 0.6)
        acc.append(cls == df.loc[df["track"] == k, "motion"].iloc[0])
        if cls == "confined":
            mk, _ = sp.msd_track(f, xy, 33)
            radii.append(sp.fit_msd_confined(np.arange(1, 34) * 0.02, mk)["R"])
    assert np.mean(acc) > 0.9
    assert abs(np.median(radii) / 0.2 - 1) < 0.15
