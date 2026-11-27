"""Drift correction, blink merging, rendering, FRC and SOFI against ground truth."""
import numpy as np
import pandas as pd
import pytest

from smlmkit import core_drift as cd
from smlmkit import synth_smlm
from smlmkit.core_link import merge_blinks
from smlmkit.core_render import frc_resolution, render_gauss, render_hist
from smlmkit.core_sofi import fit_gaussian_width, sofi2_auto
from smlmkit.tools.postproc import _filament_data, true_bursts
from smlmkit.tools.resolution import _demo_sofi


def test_rcc_recovers_drift():
    df, dr, _ = _filament_data()
    est, info = cd.rcc_drift(df, 10, 30)
    assert cd.drift_error(est, dr) < 5.0
    assert np.ptp(dr[:, 0]) > 100  # the test is not trivial


def test_fiducial_drift():
    df, dr, _ = _filament_data()
    est, info = cd.fiducial_drift(df, 0.8)
    assert info["n_fiducials"] == 3
    assert cd.drift_error(est, dr) < 3.0


def test_fiducials_missing_raises():
    df, _, _ = _filament_data(fiducials=False)
    with pytest.raises(ValueError):
        cd.fiducial_drift(df, 0.95)


def test_merge_blinks_counts_events():
    df, dr, _ = _filament_data(drift=False, fiducials=False)
    merged, g = merge_blinks(df, 30, 1)
    nb = true_bursts(df)
    assert abs(len(merged) - nb) / nb < 0.05
    purity = (pd.Series(df["emitter"].to_numpy()).groupby(g).nunique() == 1).mean()
    assert purity > 0.95
    assert merged["precision"].median() < df["precision"].median()


def test_merge_empty():
    out, g = merge_blinks(pd.DataFrame({"frame": [], "x": [], "y": []}), 30, 1)
    assert len(out) == 0 and len(g) == 0


def test_render_conserves_counts():
    rng = np.random.default_rng(0)
    x, y = rng.uniform(100, 900, 500), rng.uniform(100, 900, 500)
    box = (0, 0, 1000, 1000)
    assert render_hist(x, y, 10, box).sum() == 500
    assert render_gauss(x, y, np.full(500, 8.0), 10, box).sum() == pytest.approx(500, rel=0.01)


def test_frc_tracks_precision():
    good, _, _ = _filament_data(drift=False, fiducials=False, photons=1200.0)
    poor, _, _ = _filament_data(drift=False, fiducials=False, photons=300.0)
    r1 = frc_resolution(good, 5)["resolution"]
    r2 = frc_resolution(poor, 5)["resolution"]
    assert r2 > 1.5 * r1
    assert 2 * good["precision"].median() < r1 < 6 * good["precision"].median()


def test_frc_needs_data():
    with pytest.raises(ValueError):
        frc_resolution(pd.DataFrame({"frame": [0, 1], "x": [0.0, 1.0], "y": [0.0, 1.0]}))


def test_drift_uncorrected_worsens_frc():
    df, dr, _ = _filament_data(fiducials=False)
    corrected = cd.apply_drift(df, cd.rcc_drift(df, 10, 30)[0])
    assert frc_resolution(corrected, 5)["resolution"] < 0.6 * frc_resolution(df, 5)["resolution"]


def test_sofi_narrows_psf_by_sqrt2():
    d = _demo_sofi()
    mean, ac = d["movie"].mean(axis=0), sofi2_auto(d["movie"], 1)
    ratios = [fit_gaussian_width(ac, x, y) / fit_gaussian_width(mean, x, y) for x, y in d["isolated_px"]]
    assert 0.62 < np.mean(ratios) < 0.8


def test_sofi_rejects_short_movie():
    with pytest.raises(ValueError):
        sofi2_auto(np.zeros((1, 8, 8)), 1)


def test_blink_matrix_bleaching():
    on = synth_smlm.blink_matrix(200, 2000, p_on=0.01, p_off=0.5, p_bleach=0.2, seed=1)
    assert on[:, -200:].sum() < on[:, :200].sum()  # molecules bleach over time
