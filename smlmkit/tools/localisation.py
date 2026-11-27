"""Localisation: detect single molecules in camera frames and fit them with sub-pixel precision; compare measured
precision with the Cramer-Rao lower bound and the Thompson / Mortensen formulas."""
from __future__ import annotations

import numpy as np

from .. import core_psf as cp
from .. import synth, synth_smlm
from ..core_localize import localize_movie, match_to_truth, robust_sd
from ..registry import Param, Tool, register
from ..results import Result
from .common import hist_series, line, locs_image, unpack

CAMERA_PARAMS = [
    Param("pixel", "Pixel size", "float", 100.0, "Size of one camera pixel in the sample plane (camera pixel / "
          "magnification).", 20, 500, 1, unit="nm"),
    Param("gain", "Camera gain", "float", 2.0, "ADU (grey levels) per photo-electron. For EMCCDs use the overall "
          "gain including EM gain.", 0.01, 500, 0.01, unit="ADU/e-"),
    Param("offset", "Camera offset", "float", 100.0, "Grey level of a dark pixel (camera baseline), subtracted "
          "before converting to photons.", 0, 10000, 1, unit="ADU"),
    Param("readnoise", "Read noise", "float", 1.5, "RMS read noise in photo-electrons (sCMOS ~1-2). Used by the "
          "MLE fit as a variance shift (Huang et al. 2013).", 0, 100, 0.1, unit="e-"),
]


def _demo_loc():
    em = synth_smlm.rings(n_rings=10, radius=200, per_ring=20, fov=6400, seed=3)
    movie, truth = synth_smlm.simulate_movie(em, n_frames=400, p_on=0.005, seed=3)
    return {"movie": movie, "truth": truth, "emitters": em}


def _run_loc(data, pixel, psf_sigma, threshold, method, gain, offset, readnoise):
    movie, t = unpack(data, "movie")
    movie = np.asarray(movie, float)
    if movie.ndim == 2:
        movie = movie[None]
    s_px = psf_sigma / pixel
    locs = localize_movie(movie, pixel, s_px, threshold, method, gain, offset, readnoise)
    good = locs[locs["fit_ok"]] if len(locs) else locs
    res = Result(title="Localisation")
    res.metric("Localisations", len(good), help="Fits that converged with a plausible width (out of "
               f"{len(locs)} candidates).")
    if len(good):
        res.metric("Median photons", float(good["photons"].median()), "ph", "Fitted photons per localisation.")
        res.metric("Median precision (CRLB)", float(good["precision"].median()), "nm",
                   "Cramer-Rao lower bound from the fitted spot: the best precision any unbiased estimator can reach.")
    if "truth" in t and len(good):
        pairs, rec, prec = match_to_truth(good, t["truth"], radius=2 * psf_sigma)
        res.metric("Recall", rec, help="Fraction of true on-emitters (all frames) that were localised.")
        res.metric("Precision (detections)", prec, help="Fraction of localisations that match a true emitter.")
        sd = robust_sd(pairs["dx"])
        res.metric("Measured error SD (x)", sd, "nm", "Robust SD (1.4826 x MAD) of fitted minus true x for matched "
                   "localisations. Overlapping emitters make a few large errors that the robust SD ignores.")
        z = robust_sd(pairs["dx"] / pairs["precision"])
        res.metric("Error / CRLB", z, help="Robust SD of (error / per-localisation CRLB). 1.0 = the fit reaches the "
                   "theoretical limit; MLE should be ~1, least squares ~1.1-1.3.")
    img, rpx, box = locs_image(good, px=12.5, box=(0, 0, movie.shape[2] * pixel, movie.shape[1] * pixel)) \
        if len(good) else (np.zeros((8, 8)), 1, None)
    res.image("Sum of frames (diffraction-limited)", movie.mean(axis=0), "What a conventional image of the same "
              "field looks like.", cmap="gray")
    res.image("Super-resolution rendering", img, f"Each localisation drawn as a Gaussian of its precision "
              f"({rpx:g} nm pixels).", cmap="fire")
    f0 = int(np.argmax(np.bincount(good["frame"], minlength=len(movie)))) if len(good) else 0
    fl = good[good["frame"] == f0] if len(good) else good
    res.image(f"Frame {f0} with detections", movie[f0], "Circles: fitted positions in this frame.", cmap="magma",
              overlay=[{"x": (fl["x"] / pixel - 0.5).tolist(), "y": (fl["y"] / pixel - 0.5).tolist(),
                        "color": "#3dff8f", "r": 4}] if len(fl) else None)
    if "truth" in t and len(good) and len(pairs):
        s, e = hist_series(pairs["dx"], 41, "fitted - true x", rng=(-40, 40))
        sd0 = float(pairs["precision"].median())
        xx = np.linspace(-40, 40, 200)
        g = len(pairs) * (e[1] - e[0]) * np.exp(-xx ** 2 / (2 * sd0 ** 2)) / (np.sqrt(2 * np.pi) * sd0)
        res.plot("Localisation error vs the CRLB", [s, line(xx, g, f"Gaussian, SD = median CRLB ({sd0:.1f} nm)")],
                 "error in x (nm)", "localisations",
                 caption="If the histogram is wider than the curve, the fit does worse than the theoretical limit.")
        ph = pairs.sample(min(len(pairs), 800), random_state=0)
        res.plot("Fitted vs true photons", [{"name": "localisations", "x": ph["photons_true"],
                                            "y": ph["photons_fit"], "kind": "scatter"},
                                           line([0, ph["photons_true"].max()], [0, ph["photons_true"].max()], "y = x",
                                                dash=True)], "true photons", "fitted photons")
    if len(good):
        cols = ["frame", "x", "y", "photons", "bg", "sigma", "precision"]
        res.table("Localisations (nm)", cols, good[cols].round(2).to_numpy())
    res.note(f"Method **{method.upper()}**: {len(good)} localisations. Coordinates are in nm with the origin at the "
             "top-left corner of the first pixel; feed this table to drift correction, rendering or clustering.")
    return res


def _demo_prec():
    return {}


def precision_curves(photons, bg, psf_sigma, pixel, readnoise, n_spots=300, W=11, seed=0):
    """Measured x-precision (nm) of MLE and LSQ fits on simulated spots plus the theoretical curves."""
    s_px = psf_sigma / pixel
    rows = []
    for k, n in enumerate(photons):
        rois, truth = synth.spot_rois(n_spots, n, bg, s_px, W=W, readnoise=readnoise, seed=seed + k)
        out = {"photons": n}
        for m in ("mle", "lsq"):
            f = cp.fit_rois(rois, m, sigma=s_px, readnoise=readnoise)
            err = (f["x"] - truth[:, 0]) * pixel
            out[m] = float(np.std(err))
            out[m + "_bias"] = float(np.mean(err))
        out["crlb"] = float(cp.crlb_xy([n], bg, s_px, W=W, readnoise=readnoise)[0] * pixel)
        out["thompson"] = float(cp.thompson_sd(n, np.sqrt(bg + readnoise ** 2), psf_sigma, pixel))
        out["mort_lsq"] = float(cp.mortensen_lsq_sd(n, bg + readnoise ** 2, psf_sigma, pixel))
        out["mort_mle"] = float(cp.mortensen_mle_sd(n, bg + readnoise ** 2, psf_sigma, pixel)[0])
        rows.append(out)
    return rows


def _run_prec(data, psf_sigma, pixel, bg, readnoise, n_spots):
    ph = np.geomspace(100, 20000, 10).round()
    rows = precision_curves(ph, bg, psf_sigma, pixel, readnoise, n_spots)
    col = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    res = Result(title="Localisation precision vs photons")
    hi = ph >= 300
    res.metric("MLE / CRLB", float(np.mean(col["mle"][hi] / col["crlb"][hi])), help="Mean ratio of measured MLE "
               "precision to the pixelated Cramer-Rao bound (>= 300 photons). 1 = efficient estimator.")
    res.metric("LSQ / CRLB", float(np.mean(col["lsq"][hi] / col["crlb"][hi])), help="Least squares is not "
               "efficient for Poisson data: Mortensen et al. predict sqrt(16/9) = 1.33 at high signal.")
    res.metric("LSQ / Mortensen LSQ", float(np.mean(col["lsq"][hi] / col["mort_lsq"][hi])),
               help="Agreement of measured least-squares precision with the Mortensen formula.")
    i1k = int(np.argmin(np.abs(ph - 1000)))
    res.metric(f"MLE precision at {int(ph[i1k])} ph", float(col["mle"][i1k]), "nm",
               help="Measured SD of the fitted x position.")
    res.plot("Precision vs photons (log-log)", [
        {"name": "MLE (measured)", "x": ph, "y": col["mle"], "kind": "scatter", "color": "var(--accent)"},
        {"name": "LSQ (measured)", "x": ph, "y": col["lsq"], "kind": "scatter", "color": "var(--accent2)"},
        line(ph, col["crlb"], "CRLB (pixelated Gaussian)", "var(--accent)"),
        line(ph, col["mort_lsq"], "Mortensen LSQ", "var(--accent2)", dash=True),
        line(ph, col["thompson"], "Thompson 2002", "var(--accent3)", dash=True),
        line(ph, col["mort_mle"], "Mortensen MLE", "#c6d4ee", dash=True)],
        "photons per spot", "x precision (nm)", logx=True, logy=True,
        caption="Points: SD of fitted minus true x over simulated spots. Lines: theory.")
    res.plot("Ratio to the CRLB", [line(ph, col["mle"] / col["crlb"], "MLE"),
                                   line(ph, col["lsq"] / col["crlb"], "LSQ"),
                                   line(ph, np.full(len(ph), np.sqrt(16 / 9)), "sqrt(16/9)", dash=True)],
             "photons per spot", "measured / CRLB", logx=True)
    res.table("Precision table (nm)", ["photons", "MLE", "LSQ", "CRLB", "Thompson", "Mortensen LSQ",
                                       "Mortensen MLE", "MLE bias"],
              [[int(r["photons"]), r["mle"], r["lsq"], r["crlb"], r["thompson"], r["mort_lsq"], r["mort_mle"],
                r["mle_bias"]] for r in rows])
    res.note("Maximum likelihood with a Poisson noise model reaches the Cramer-Rao bound; least squares is about "
             "16/9 worse in variance at high photon counts. At very low photon counts both deviate because the "
             "fitter also has to find the background and width. Precision scales as 1 / sqrt(photons) until "
             "background dominates.")
    return res


register(Tool(
    id="localize", title="Single-molecule localisation", area="Localisation", level="routine",
    summary="Detect blinking molecules in each frame and fit a pixel-integrated Gaussian (MLE or least squares).",
    help="""**What it does.** Turns a PALM / STORM / DNA-PAINT movie into a table of molecule positions with
nanometre precision: candidate detection, sub-pixel Gaussian fitting and a per-localisation precision estimate.

**When to use it.** The first step of any single-molecule localisation microscopy (SMLM) analysis, and for
single-particle tracking movies before linking.

**How it works.** (1) Camera counts are converted to photons: (ADU - offset) / gain. (2) Candidates are local maxima of
a difference-of-Gaussians band-pass filter above `threshold` x the robust noise SD. (3) A window around each candidate
is fitted with a Gaussian PSF integrated over each pixel, `mu = b + N Ex Ey`, by Levenberg-Marquardt, either
maximising the Poisson likelihood (MLE; Smith et al. 2010) or minimising squared residuals (LSQ). (4) The precision of
each fit is the Cramer-Rao lower bound from the Fisher information of the fitted model.

**Pitfalls.** Overlapping emitters (too many molecules on per frame) give biased, wrong positions: keep the density
low or use multi-emitter fitting. Wrong gain/offset breaks the photon numbers and the MLE noise model. The Gaussian is
an approximation of the real PSF; for large defocus or 3-D work use a calibrated PSF.

**On the demo data.** 400 frames of 64 x 64 px (100 nm pixels) of rings (radius 200 nm) with blinking dye and sCMOS
noise. With MLE the measured error is about 1.1 x the CRLB at ~95 % recall. In a denser test (4x higher switching-on
rate) recall fell to 77 % and about 10 % of localisations had errors > 50 nm from overlapping PSFs.""",
    input_kind="stack", run=_run_loc, demo=_demo_loc,
    input_help="Multi-page TIFF movie (frames x rows x cols) in camera counts (ADU). Set pixel size, gain and offset.",
    params=[CAMERA_PARAMS[0],
            Param("psf_sigma", "PSF sigma", "float", 120.0, "Expected Gaussian SD of the spot in the sample plane; "
                  "about 0.21 x wavelength / NA (~95 nm at 670 nm, NA 1.49), larger with defocus.", 40, 500, 1,
                  unit="nm"),
            Param("threshold", "Detection threshold", "float", 5.0, "Peaks of the filtered image must exceed this many "
                  "robust noise SDs. Lower finds dimmer molecules but more false spots.", 2, 30, 0.5),
            Param("method", "Fit method", "choice", "mle", "mle = Poisson maximum likelihood (best precision); lsq = "
                  "least squares (faster to explain, ~1.3x worse in variance).", choices=["mle", "lsq"]),
            *CAMERA_PARAMS[1:]],
    references=["Smith C.S., Joseph N., Rieger B., Lidke K.A. (2010) Fast, single-molecule localization that achieves "
                "theoretically minimum uncertainty. Nat Methods 7:373-375.",
                "Ovesny M., Krizek P., Borkovec J., Svindrych Z., Hagen G.M. (2014) ThunderSTORM: a comprehensive "
                "ImageJ plug-in for PALM and STORM data analysis and super-resolution imaging. Bioinformatics "
                "30:2389-2390.",
                "Huang F. et al. (2013) Video-rate nanoscopy using sCMOS camera-specific single-molecule localization "
                "algorithms. Nat Methods 10:653-658."],
    tags=["PALM", "STORM", "DNA-PAINT", "fitting", "MLE"],
))

register(Tool(
    id="precision_bound", title="Precision vs photons (CRLB)", area="Localisation", level="advanced",
    summary="Simulate and fit spots at many photon counts; compare MLE and least squares with the Cramer-Rao bound "
            "and the Thompson and Mortensen formulas.",
    help="""**What it does.** Shows how localisation precision depends on photons and background, and how close the
two common estimators come to the theoretical limit, by fitting thousands of simulated spots with known positions.

**When to use it.** Choosing a dye, exposure or camera; checking that a fitting pipeline is efficient; quoting an
expected precision; understanding why MLE is worth using.

**How it works.** For each photon count, spots with random sub-pixel positions are simulated with Poisson noise
(plus Gaussian read noise), then fitted by MLE and LSQ. The measured SD of (fit - truth) is compared with: the
Cramer-Rao lower bound (CRLB) from the Fisher information of the pixel-integrated Gaussian, `I_ij = sum_k dmu_k/dθi
dmu_k/dθj / mu_k`; Thompson et al. 2002, `var = (s^2 + a^2/12)/N + 8 pi s^4 b^2 / (a^2 N^2)`; and Mortensen et al.
2010, `var = sa^2/N (16/9 + 8 pi sa^2 b / (N a^2))` for least squares, with sa^2 = s^2 + a^2/12.

**Pitfalls.** All formulas assume a Gaussian PSF, a uniform background and an in-focus molecule. For EMCCD cameras
multiply the variance by the excess-noise factor 2. Thompson's formula was derived for least squares but omits the
16/9 factor, so it coincides with the MLE limit rather than with least squares.

**On the demo data.** 120 nm PSF, 100 nm pixels, 10 background photons per pixel, 1.5 e- read noise, 300 spots per
level: MLE sits on the CRLB (measured ratio 1.00) and LSQ about 1.19 x above it, within 2 % of Mortensen's
least-squares formula.""",
    input_kind="none", run=_run_prec, demo=_demo_prec,
    input_help="No file: the tool simulates spots from the parameters.",
    params=[Param("psf_sigma", "PSF sigma", "float", 120.0, "Gaussian SD of the PSF in the sample plane.", 40, 400, 1,
                  unit="nm"),
            Param("pixel", "Pixel size", "float", 100.0, "Camera pixel size in the sample plane.", 20, 300, 1,
                  unit="nm"),
            Param("bg", "Background", "float", 10.0, "Expected background photons per pixel per frame.", 0, 500, 1,
                  unit="ph/px"),
            Param("readnoise", "Read noise", "float", 1.5, "Camera read noise (RMS photo-electrons).", 0, 20, 0.1,
                  unit="e-"),
            Param("n_spots", "Spots per level", "int", 300, "Simulated spots per photon level (more = smoother "
                  "curves, slower).", 50, 2000, 50)],
    references=["Thompson R.E., Larson D.R., Webb W.W. (2002) Precise nanometer localization analysis for individual "
                "fluorescent probes. Biophys J 82:2775-2783.",
                "Mortensen K.I., Churchman L.S., Spudich J.A., Flyvbjerg H. (2010) Optimized localization analysis for "
                "single-molecule tracking and super-resolution microscopy. Nat Methods 7:377-381.",
                "Ober R.J., Ram S., Ward E.S. (2004) Localization accuracy in single-molecule microscopy. Biophys J "
                "86:1185-1200."],
    tags=["CRLB", "precision", "Fisher information"],
))
