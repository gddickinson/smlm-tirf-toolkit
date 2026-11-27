"""Astigmatic 3-D localisation: calibrate the PSF width vs z on a bead stack, then read z from spot ellipticity."""
from __future__ import annotations

import numpy as np

from .. import core_astig as ca
from ..core_localize import detect_candidates, extract_rois
from ..core_psf import fit_rois
from ..registry import Param, Tool, register
from ..results import Result
from .common import line, unpack


def _demo():
    stack, z = ca.bead_stack()
    rois, zt = ca.astig_spots(n=400)
    return {"stack": stack * 2.0 + 100.0, "test_rois": rois, "test_z": zt}


def calibrate_stack(stack, z, sigma_px=1.3, W=15, max_beads=10):
    """Find beads in the maximum projection, fit an elliptical Gaussian to each in every frame.
    Returns (z repeated per bead, sx, sy, bead index) for converged fits."""
    proj = stack.max(axis=0)
    peaks = detect_candidates(proj, sigma_px * 1.5, threshold=8.0, min_dist=W // 2)
    if len(peaks) == 0:
        raise ValueError("no bead found in the maximum projection")
    order = np.argsort(-proj[peaks[:, 0], peaks[:, 1]])
    peaks = peaks[order][:max_beads]
    zs, sx, sy, bead = [], [], [], []
    for f, frame in enumerate(stack):
        rois, _ = extract_rois(frame, peaks, W)
        if len(rois) == 0:
            continue
        fit = fit_rois(rois, "mle", sigma=sigma_px, astig=True)
        ok = fit["converged"] & (fit["N"] > 0)
        zs += [z[f]] * int(ok.sum())
        sx += list(fit["sx"][ok])
        sy += list(fit["sy"][ok])
        bead += list(np.nonzero(ok)[0])
    if not zs:
        raise ValueError("bead fits failed: check the window size and camera settings")
    return np.array(zs), np.array(sx), np.array(sy), np.array(bead)


def _run(data, z_step, z_center_frame, pixel, gain, offset, z_range):
    stack, t = unpack(data, "stack")
    stack = (np.asarray(stack, float) - offset) / gain
    if stack.ndim != 3 or len(stack) < 7:
        raise ValueError("need a z-stack with at least 7 frames")
    c = (len(stack) - 1) / 2 if z_center_frame < 0 else z_center_frame
    z = (np.arange(len(stack)) - c) * z_step
    zz, sx, sy, bead = calibrate_stack(stack, z)
    cal = ca.fit_calibration(zz, sx, sy)
    zr = (max(z.min(), -z_range), min(z.max(), z_range))
    zest, _ = ca.z_from_widths(sx, sy, cal, z_range=(z.min(), z.max()))
    inr = (zz >= zr[0]) & (zz <= zr[1])
    self_rmse = float(np.sqrt(np.nanmean((zest[inr] - zz[inr]) ** 2)))
    res = Result(title="Astigmatic z calibration")
    res.metric("Beads used", int(len(np.unique(bead))), help="Beads detected in the maximum projection and fitted.")
    res.metric("Focus x / y", f"{cal['x'][1]:.0f} / {cal['y'][1]:.0f}", "nm", "z of the narrowest width per axis "
               "(parameter c). Their difference is the astigmatic focal separation.")
    res.metric("Calibration z RMSE", self_rmse, "nm", "z read back from the calibration stack's own widths vs the "
               "stage position, within the usable range.")
    res.metric("Fit RMS (x, y)", f"{cal['rms_x'] * pixel:.1f}, {cal['rms_y'] * pixel:.1f}", "nm",
               "RMS of measured minus model widths.")
    zg = np.linspace(z.min(), z.max(), 300)
    res.plot("Calibration curves", [
        {"name": "sigma x (beads)", "x": zz, "y": sx * pixel, "kind": "scatter", "color": "var(--accent)"},
        {"name": "sigma y (beads)", "x": zz, "y": sy * pixel, "kind": "scatter", "color": "var(--accent3)"},
        line(zg, ca.width_model(zg, *cal["x"]) * pixel, "model x", "var(--accent)"),
        line(zg, ca.width_model(zg, *cal["y"]) * pixel, "model y", "var(--accent3)")],
        "z (nm)", "PSF sigma (nm)", caption="sigma(z) = s0 sqrt(1 + u^2 + A u^3 + B u^4), u = (z - c) / d.")
    res.table("Calibration parameters", ["axis", "s0 (nm)", "c (nm)", "d (nm)", "A", "B"],
              [[k, cal[k][0] * pixel, cal[k][1], cal[k][2], cal[k][3], cal[k][4]] for k in ("x", "y")])
    b0 = int(np.bincount(bead).argmax())
    picks = np.linspace(0, len(stack) - 1, 5).astype(int)
    proj = stack.max(axis=0)
    pk = detect_candidates(proj, 2.0, 8.0, 7)
    if len(pk):
        pk = pk[np.argsort(-proj[pk[:, 0], pk[:, 1]])][b0:b0 + 1]
        tiles = [extract_rois(stack[i], pk, 15)[0][0] for i in picks]
        tiles = [tl / tl.max() for tl in tiles]
        res.image("Bead through focus", np.concatenate(tiles, axis=1), "z = " + ", ".join(f"{z[i]:.0f}" for i in picks)
                  + " nm: the spot is stretched along one axis below focus and the other above.", cmap="magma")
    if "test_rois" in t:
        f = fit_rois(t["test_rois"], "mle", sigma=1.3, astig=True)
        ze, _ = ca.z_from_widths(f["sx"], f["sy"], cal, z_range=zr)
        err = ze - t["test_z"]
        res.metric("Test spots z RMSE", float(np.sqrt(np.nanmean(err ** 2))), "nm", "Independent simulated spots "
                   "(3000 photons, 20 background) with known z, located with this calibration.")
        res.metric("Test spots outside range", float(np.mean(np.isnan(ze))), help="Fraction whose best z was at the "
                   "edge of the usable range (rejected).")
        res.plot("Estimated vs true z (test spots)", [
            {"name": "spots", "x": t["test_z"], "y": ze, "kind": "scatter"},
            line([zr[0], zr[1]], [zr[0], zr[1]], "y = x", dash=True)], "true z (nm)", "estimated z (nm)")
        bins = np.linspace(zr[0], zr[1], 9)
        mids = 0.5 * (bins[1:] + bins[:-1])
        rm = [float(np.sqrt(np.nanmean(err[(t["test_z"] >= a) & (t["test_z"] < b)] ** 2)))
              for a, b in zip(bins[:-1], bins[1:])]
        res.plot("Axial error vs depth", [{"name": "z RMSE", "x": mids, "y": rm, "kind": "bar"}], "true z (nm)",
                 "RMSE (nm)", caption="z precision is best between the two foci and degrades where both widths grow.")
    res.note("Apply the calibration to elliptical-Gaussian fits of your sample (sx, sy per localisation). Calibrate "
             "with beads in the same medium as the sample or correct for refractive-index mismatch (axial "
             "positions in water imaged through oil are compressed by roughly n2 / n1).")
    return res


register(Tool(
    id="astig_3d", title="Astigmatic 3-D calibration", area="Localisation", level="advanced",
    summary="Calibrate PSF width vs z from a bead z-stack and recover the axial position of single molecules "
            "from their ellipticity.",
    help="""**What it does.** Builds the calibration that turns 2-D localisation into 3-D: a cylindrical lens in the
emission path makes the spot elongated in x on one side of focus and in y on the other, and the widths measured on a
bead scanned through z tell you each molecule's height.

**When to use it.** 3-D STORM / PALM / DNA-PAINT with an astigmatic lens, and 3-D tracking with the same optics.

**How it works.** Beads are detected in the maximum projection; every frame is fitted with an elliptical Gaussian
(x, y, N, b, sx, sy) by Poisson MLE. Each axis is fitted with `sigma(z) = s0 sqrt(1 + u^2 + A u^3 + B u^4)`,
`u = (z - c)/d` (Huang et al. 2008). For a molecule, z is the value minimising
`(sqrt(sx) - sqrt(sx(z)))^2 + (sqrt(sy) - sqrt(sy(z)))^2` on a 1 nm grid.

**Pitfalls.** The calibration is only valid within the range where the two curves are distinct (about +-500 nm);
outside it z is ambiguous. Beads must be in the same refractive-index medium as the sample, otherwise axial distances
are scaled. Drift during the bead scan bends the curves.

**On the demo data.** A synthetic 61-frame bead stack (4 beads, 20 nm steps, foci at -250 / +250 nm) and 400 test
spots with known z: the fitted calibration reproduces the true curves, and test spots are located with about 15 nm
z RMSE (3000 photons).""",
    input_kind="stack", run=_run, demo=_demo,
    input_help="Multi-page TIFF bead z-stack (one frame per z step, ADU) with one or more isolated beads.",
    params=[Param("z_step", "z step", "float", 20.0, "Stage step between frames of the bead stack.", 1, 500, 1,
                  unit="nm"),
            Param("z_center_frame", "Focus frame", "int", -1, "Frame index taken as z = 0; -1 = the middle frame.",
                  -1, 10000, 1),
            Param("pixel", "Pixel size", "float", 100.0, "Camera pixel size in the sample plane.", 20, 500, 1,
                  unit="nm"),
            Param("gain", "Camera gain", "float", 2.0, "ADU per photo-electron.", 0.01, 500, 0.01, unit="ADU/e-"),
            Param("offset", "Camera offset", "float", 100.0, "Dark-pixel grey level.", 0, 10000, 1, unit="ADU"),
            Param("z_range", "Usable range", "float", 500.0, "Half-width of the z range where results are trusted.",
                  100, 2000, 10, unit="nm")],
    references=["Huang B., Wang W., Bates M., Zhuang X. (2008) Three-dimensional super-resolution imaging by "
                "stochastic optical reconstruction microscopy. Science 319:810-813.",
                "Holtzer L., Meckel T., Schmidt T. (2007) Nanometric three-dimensional tracking of individual quantum "
                "dots in cells. Appl Phys Lett 90:053902."],
    tags=["3-D", "astigmatism", "calibration"],
))
