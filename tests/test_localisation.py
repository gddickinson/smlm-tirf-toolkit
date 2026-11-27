"""Localisation, precision bounds, astigmatic 3-D and TIRF physics against ground truth."""
import numpy as np
import pytest

from smlmkit import core_astig as ca
from smlmkit import core_psf as cp
from smlmkit import synth, synth_smlm
from smlmkit.core_localize import detect_candidates, localize_movie, match_to_truth, robust_sd
from smlmkit.tools.tirf import critical_angle, interface_intensity, penetration_depth


@pytest.mark.parametrize("n", [500, 3000])
def test_mle_reaches_crlb_and_lsq_matches_mortensen(n):
    rois, truth = synth.spot_rois(800, n, 10, 1.3, W=11, seed=n)
    crlb = cp.crlb_xy([n], 10, 1.3)[0]
    mle = cp.fit_rois(rois, "mle", sigma=1.3)
    lsq = cp.fit_rois(rois, "lsq", sigma=1.3)
    assert 0.9 < np.std(mle["x"] - truth[:, 0]) / crlb < 1.12
    assert 0.9 < np.std(lsq["x"] - truth[:, 0]) / cp.mortensen_lsq_sd(n, 10, 1.3, 1.0) < 1.1
    assert abs(np.median(mle["N"]) / n - 1) < 0.03  # photons unbiased
    assert abs(np.mean(mle["x"] - truth[:, 0])) < 0.02  # no position bias (px)


def test_analytic_formulas_agree_with_pixel_crlb():
    n = np.array([300.0, 1000.0, 5000.0])
    num = cp.crlb_xy(n, 10, 1.3) * 100
    assert np.allclose(cp.mortensen_mle_sd(n, 10, 130, 100), num, rtol=0.08)
    assert np.allclose(cp.mortensen_mle_sd(n, 0, 130, 100), np.sqrt((130 ** 2 + 100 ** 2 / 12) / n), rtol=1e-6)


def test_fit_empty_and_bad_method():
    assert len(cp.fit_rois(np.zeros((0, 9, 9)))["x"]) == 0
    with pytest.raises(ValueError):
        cp.fit_rois(np.ones((2, 9, 9)), method="nope")


def test_localize_movie_recall_and_precision():
    em = synth_smlm.rings(n_rings=10, radius=200, per_ring=20, seed=3)
    movie, truth = synth_smlm.simulate_movie(em, n_frames=300, p_on=0.005, seed=3)
    locs = localize_movie(movie, threshold=5)
    pairs, recall, prec = match_to_truth(locs[locs["fit_ok"]], truth, 240)
    assert recall > 0.88 and prec > 0.97
    assert robust_sd(pairs["dx"] / pairs["precision"]) < 1.25


def test_no_detections_on_flat_noise():
    rng = np.random.default_rng(0)
    frame = rng.normal(100, 2, (64, 64))
    assert len(detect_candidates(frame, 1.2, 8.0)) == 0
    out = localize_movie(np.full((3, 32, 32), 100.0) + rng.normal(0, 1, (3, 32, 32)), threshold=10)
    assert len(out) == 0


def test_astigmatic_calibration_and_z():
    stack, z = ca.bead_stack(n_beads=2, seed=2)
    W = 15 + 12
    from smlmkit.tools.astig import calibrate_stack
    zz, sx, sy, _ = calibrate_stack(stack, z)
    cal = ca.fit_calibration(zz, sx, sy)
    assert abs(cal["x"][1] - ca.TRUE_X[1]) < 15 and abs(cal["y"][1] - ca.TRUE_Y[1]) < 15
    rois, zt = ca.astig_spots(n=300, seed=4)
    f = cp.fit_rois(rois, "mle", sigma=1.3, astig=True)
    ze, _ = ca.z_from_widths(f["sx"], f["sy"], cal, z_range=(-500, 500))
    assert np.sqrt(np.nanmean((ze - zt) ** 2)) < 30
    assert W == stack.shape[1]


def test_tirf_physics():
    assert critical_angle(1.518, 1.33) == pytest.approx(61.18, abs=0.02)
    assert float(penetration_depth(70, 488, 1.518, 1.33)) == pytest.approx(75.3, abs=0.2)
    assert np.isnan(penetration_depth(50, 488, 1.518, 1.33))
    d = penetration_depth(np.array([62, 70, 80]), 488, 1.518, 1.33)
    assert np.all(np.diff(d) < 0)  # steeper angle -> shallower field
    i_s, i_p = interface_intensity(70, 1.518, 1.33)
    assert i_s > 0 and i_p > 0
    with pytest.raises(ValueError):
        critical_angle(1.33, 1.518)
