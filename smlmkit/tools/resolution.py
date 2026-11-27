"""Resolution and fluctuation imaging: Fourier ring correlation of localisation data, and SOFI on blinking movies."""
from __future__ import annotations

import numpy as np

from .. import synth_smlm
from ..core_render import frc_resolution
from ..core_sofi import fit_gaussian_width, sofi2_auto, sofi2_cross
from ..registry import Param, Tool, register
from ..results import Result
from .common import line, need_cols, unpack
from .postproc import LOCS_HELP, _filament_data


def _demo_frc():
    out = {}
    for ph in (1200.0, 300.0):
        df, _, _ = _filament_data(drift=False, fiducials=False, photons=ph)
        out[ph] = df
    return {"locs": out[1200.0], "locs_dim": out[300.0]}


def _run_frc(data, px, split, block, threshold):
    df, t = unpack(data, "locs")
    need_cols(df, ["x", "y"], "localisation table")
    if split == "blocks" and df["frame"].nunique() < 4:
        raise ValueError("block splitting needs several frames; use split = random")
    r = frc_resolution(df, px=px, split=split, block=block, threshold=threshold)
    res = Result(title="Fourier ring correlation")
    res.metric("FRC resolution", r["resolution"], "nm", f"1 / spatial frequency where the smoothed FRC drops below "
               f"{threshold:.3g}. Mean curve over 3 random splits.")
    rep = r["repeats"][np.isfinite(r["repeats"])]
    if len(rep) > 1:
        res.metric("Spread over splits", float(np.std(rep)), "nm", "SD of the resolution over the 3 random splits.")
    if "precision" in df:
        res.metric("Median precision", float(df["precision"].median()), "nm", "For comparison: FRC resolution is "
                   "typically 2-4 x the precision when labelling is dense.")
    q = r["q_per_nm"]
    series = [line(q, r["frc"], f"FRC ({len(df)} locs)", "var(--accent)")]
    if "locs_dim" in t:
        r2 = frc_resolution(t["locs_dim"], px=px, split=split, block=block, threshold=threshold)
        series.append(line(q[: len(r2["frc"])], r2["frc"], "same structure, 4x fewer photons", "var(--accent2)"))
        res.metric("Resolution at 4x fewer photons", r2["resolution"], "nm", "Demo only: identical structure "
                   "simulated with 300 instead of 1200 median photons, so precision is ~2x worse.")
    series.append(line([0, q.max()], [threshold, threshold], f"threshold {threshold:.3g}", "var(--warn)", dash=True))
    res.plot("FRC curve", series, "spatial frequency (1/nm)", "FRC",
             caption="Correlation between images of two independent halves of the data, ring by ring in Fourier space.")
    res.table("FRC curve", ["q (1/nm)", "1/q (nm)", "FRC"],
              [[qq, 1 / qq if qq > 0 else None, f] for qq, f in zip(q[1:], r["frc"][1:])])
    res.note("Split = blocks keeps all localisations of one blink in the same half; a random split per localisation "
             "lets repeated localisations of one blink correlate across halves and reports an optimistic resolution "
             "(Nieuwenhuizen et al. 2013). FRC also needs dense enough labelling: sparse data gives a pessimistic "
             "value limited by sampling, not precision.")
    return res


def _demo_sofi():
    fil = synth_smlm.filaments(4, fov=6400, spacing=40, seed=4)
    grid = np.array([(x, y) for x in np.arange(800, 5700, 400) for y in np.arange(800, 5700, 400)], float)
    dmin = np.min(np.hypot(grid[:, None, 0] - fil[None, :, 0], grid[:, None, 1] - fil[None, :, 1]), axis=1)
    iso = []
    for k in np.argsort(-dmin):  # three spots far from every filament and from each other
        if all(np.hypot(*(grid[k] - q)) > 1500 for q in iso):
            iso.append(grid[k])
        if len(iso) == 3:
            break
    iso = np.array(iso)
    em = np.vstack([fil, iso])
    movie, truth = synth_smlm.simulate_movie(em, n_frames=500, p_on=0.2, p_off=0.5, p_bleach=0.0, photons=800,
                                             bg=20, seed=2)
    return {"movie": movie, "isolated_px": iso / 100 - 0.5, "emitters": em}


def _run_sofi(data, lag, mode, psf_sigma, pixel):
    movie, t = unpack(data, "movie")
    movie = np.asarray(movie, float)
    if movie.ndim != 3 or len(movie) < 20:
        raise ValueError("SOFI needs a movie of at least 20 frames (hundreds are better)")
    mean = movie.mean(axis=0)
    ac = sofi2_auto(movie, lag)
    res = Result(title="SOFI (2nd order)")
    res.image("Mean image (widefield)", mean, "Average of all frames: the conventional image.", cmap="gray")
    res.image("SOFI AC2", ac, f"Second-order auto-cumulant with a {lag}-frame lag.", cmap="fire")
    if mode == "cross":
        xc = sofi2_cross(movie, lag)
        res.image("SOFI XC2 (2x grid)", xc, "Cross-cumulants between neighbouring pixels give virtual pixels on a "
                  "grid twice as fine.", cmap="fire")
    if "isolated_px" in t:
        w0, w1, w2 = [], [], []
        for x, y in t["isolated_px"]:
            w0.append(fit_gaussian_width(mean, x, y))
            w1.append(fit_gaussian_width(ac, x, y))
            if mode == "cross":
                w2.append(fit_gaussian_width(xc, 2 * x, 2 * y, 8) / 2)
        w0, w1 = float(np.nanmean(w0)), float(np.nanmean(w1))
        res.metric("PSF sigma, mean image", w0 * pixel, "nm", "Fitted Gaussian width of isolated emitters.")
        res.metric("PSF sigma, AC2", w1 * pixel, "nm", "Same emitters in the SOFI image.")
        res.metric("Width ratio AC2 / mean", w1 / w0, help="Theory for 2nd-order SOFI: 1 / sqrt(2) = 0.707.")
        if w2:
            res.metric("Width ratio XC2 / mean", float(np.nanmean(w2)) / w0, help="Cross-cumulant image, measured in "
                       "original pixels.")
    r = int(round(movie.shape[1] / 2))
    prof = [line(np.arange(movie.shape[2]) * pixel, mean[r] / max(mean[r].max(), 1e-9), "mean image"),
            line(np.arange(movie.shape[2]) * pixel, ac[r] / max(ac[r].max(), 1e-9), "AC2")]
    res.plot("Line profile through the middle row", prof, "x (nm)", "normalised intensity",
             caption="SOFI suppresses the static background and narrows each emitter's profile.")
    res.note(f"PSF sigma {psf_sigma:g} nm becomes about {psf_sigma / np.sqrt(2):.0f} nm in 2nd-order SOFI. Higher "
             "orders narrow it further but amplify brightness differences between emitters (cumulants scale with "
             "brightness^n). SOFI needs independent blinking and many frames; it tolerates high labelling density "
             "where single-molecule fitting fails.")
    return res


register(Tool(
    id="frc", title="Fourier ring correlation (FRC)", area="Resolution", level="advanced",
    summary="Image resolution of localisation data from the correlation of two independent halves in Fourier space.",
    help="""**What it does.** Gives one number for how fine a detail your super-resolution image really resolves,
combining localisation precision and labelling density (Nieuwenhuizen et al. 2013; Banterle et al. 2013).

**When to use it.** Reporting image resolution, comparing conditions or dyes, checking that drift correction worked
(uncorrected drift worsens FRC).

**How it works.** Localisations are split into two halves (by blocks of frames or at random), each rendered as a
histogram at pixel `px`. With Fourier transforms F1, F2, each ring of spatial frequency q gives
`FRC(q) = sum F1 F2* / sqrt(sum |F1|^2 sum |F2|^2)`. The curve is smoothed and the resolution is 1/q where it first
drops below 1/7. The result is the mean curve of three random splits.

**Pitfalls.** Repeated localisations of the same blink in both halves inflate correlations (use block splitting or
merge blinks first). Sparse labelling limits FRC no matter how precise the localisations are. The pixel must be
several times smaller than the expected resolution.

**On the demo data.** Simulated filaments without drift at 1200 median photons, and the same structure at 300
photons: fewer photons give a clearly worse FRC resolution.""",
    input_kind="locs", run=_run_frc, demo=_demo_frc, input_help=LOCS_HELP,
    params=[Param("px", "Pixel size", "float", 5.0, "Pixel of the two rendered halves; ~1/4 of the expected "
                  "resolution or finer.", 1, 50, 0.5, unit="nm"),
            Param("split", "Split", "choice", "blocks", "blocks = alternate random blocks of frames (recommended); "
                  "random = each localisation independently (optimistic if blinks were not merged).",
                  choices=["blocks", "random"]),
            Param("block", "Block length", "int", 50, "Frames per block when splitting by blocks.", 1, 10000, 1,
                  unit="frames"),
            Param("threshold", "Threshold", "float", 1 / 7, "FRC value defining the resolution (1/7 is standard "
                  "for SMLM).", 0.05, 0.5, 0.01)],
    references=["Nieuwenhuizen R.P.J. et al. (2013) Measuring image resolution in optical nanoscopy. Nat Methods "
                "10:557-562.",
                "Banterle N., Bui K.H., Lemke E.A., Beck M. (2013) Fourier ring correlation as a resolution criterion "
                "for super-resolution microscopy. J Struct Biol 183:363-367."],
    tags=["resolution", "FRC"],
))

register(Tool(
    id="sofi", title="SOFI fluctuation super-resolution", area="Resolution", level="advanced",
    summary="Second-order SOFI: sharpen a blinking movie with pixel-wise cumulants instead of fitting molecules.",
    help="""**What it does.** Super-resolution optical fluctuation imaging uses the statistics of independent
blinking: each pixel's intensity fluctuations are correlated only with fluctuations from the same emitter, so the
second-order cumulant image has a PSF that is sqrt 2 narrower and no static background.

**When to use it.** Dense blinking samples (quantum dots, fluorescent proteins, high-density dyes) where molecules
overlap and cannot be fitted one by one; live-cell imaging with a few hundred frames.

**How it works.** With fluctuations dF = F - <F>, the auto-cumulant is `AC2(r) = < dF(r, t) dF(r, t + lag) >`.
A lag of >= 1 frame removes shot noise, which is uncorrelated in time. For emitters k with brightness e_k and PSF U,
`AC2(r) = sum_k e_k^2 <ds_k^2> U(r - r_k)^2`, and squaring a Gaussian PSF divides its width by sqrt 2.
Cross-cumulants of neighbouring pixels sample the PSF at their midpoint, giving a 2x finer grid (XC2) after dividing
by a distance factor estimated from the data (Dertinger et al. 2010).

**Pitfalls.** Brightness non-linearity: cumulants scale with brightness^2, so dim structures can vanish. Needs
independent blinking (no correlated bleaching drift; correct for bleaching trends on long movies). Gains are modest
at 2nd order.

**On the demo data.** 500 frames of blinking emitters on filaments plus three isolated emitters: the measured width
ratio AC2 / mean is 0.73, close to the theoretical
1/sqrt 2 = 0.707.""",
    input_kind="stack", run=_run_sofi, demo=_demo_sofi,
    input_help="Multi-page TIFF movie of a blinking sample (hundreds of frames).",
    params=[Param("lag", "Time lag", "int", 1, "Frames between the two factors of the cumulant; >= 1 removes shot "
                  "noise.", 0, 10, 1, unit="frames"),
            Param("mode", "Mode", "choice", "cross", "auto = AC2 only; cross = also the 2x-grid cross-cumulant image.",
                  choices=["auto", "cross"]),
            Param("psf_sigma", "PSF sigma", "float", 120.0, "Expected PSF width (used in the interpretation note).",
                  40, 500, 1, unit="nm"),
            Param("pixel", "Pixel size", "float", 100.0, "Camera pixel size in the sample plane.", 20, 500, 1,
                  unit="nm")],
    references=["Dertinger T., Colyer R., Iyer G., Weiss S., Enderlein J. (2009) Fast, background-free, 3D "
                "super-resolution optical fluctuation imaging (SOFI). PNAS 106:22287-22292.",
                "Dertinger T., Colyer R., Vogel R., Enderlein J., Weiss S. (2010) Achieving increased resolution and "
                "more pixels with superresolution optical fluctuation imaging (SOFI). Opt Express 18:18875-18885."],
    tags=["SOFI", "fluctuation", "cumulant"],
))
