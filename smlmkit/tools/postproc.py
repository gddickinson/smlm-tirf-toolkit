"""Localisation post-processing: drift correction (RCC or fiducials), merging of blinks and rendering."""
from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd

from .. import core_drift as cd
from .. import synth_smlm
from ..core_link import merge_blinks
from ..registry import Param, Tool, register
from ..results import Result
from .common import hist_series, line, locs_image, need_cols, unpack

LOCS_HELP = ("CSV of localisations: columns frame, x, y in nm (optional photons, precision). Headers such as "
             "'x [nm]' or 'X' are recognised; 'x [um]' is converted.")


@cache
def _filament_data(n_frames=5000, drift=True, fiducials=True, photons=1200.0, seed=2):
    em = synth_smlm.filaments(n_fil=8, seed=seed)
    dr = synth_smlm.drift_curve(n_frames, seed=1) if drift else None
    df = synth_smlm.simulate_locs(em, n_frames=n_frames, drift=dr, photons=photons, bg=15, seed=seed)
    if fiducials:
        rng = np.random.default_rng(seed + 9)
        fid = np.array([[700.0, 800.0], [5600.0, 1200.0], [3000.0, 5700.0]])
        rows = []
        for k, p in enumerate(fid):
            f = np.arange(n_frames)
            xy = p + rng.normal(0, 2.0, (n_frames, 2)) + (dr if dr is not None else 0)
            rows.append(pd.DataFrame({"frame": f, "x": xy[:, 0], "y": xy[:, 1], "photons": 50000.0,
                                      "precision": 2.0, "emitter": -1 - k, "x_true": p[0], "y_true": p[1]}))
        df = pd.concat([df] + rows).sort_values("frame").reset_index(drop=True)
    return df, (dr if dr is not None else np.zeros((n_frames, 2))), em


def _demo_drift():
    df, dr, _ = _filament_data()
    return {"locs": df, "drift": dr}


def _run_drift(data, method, n_segments, px, min_fraction):
    df, t = unpack(data, "locs")
    need_cols(df, ["frame", "x", "y"], "localisation table")
    if df["frame"].nunique() < 2:
        raise ValueError("drift correction needs localisations from more than one frame")
    if method == "rcc":
        drift, info = cd.rcc_drift(df, n_segments, px)
    else:
        drift, info = cd.fiducial_drift(df, min_fraction)
    corr = cd.apply_drift(df, drift)
    res = Result(title="Drift correction")
    res.metric("Drift range x / y", f"{np.ptp(drift[:, 0]):.0f} / {np.ptp(drift[:, 1]):.0f}", "nm",
               "Peak-to-peak drift over the acquisition.")
    if method == "rcc":
        res.metric("Segment pairs", info["n_pairs"], help="All pairs of time segments cross-correlated.")
        res.metric("Rejected pairs", info["n_rejected"], help="Pairs whose shift disagreed with the least-squares "
                   "solution by more than 30 nm (outliers).")
    else:
        res.metric("Fiducials", info["n_fiducials"], help="Markers present in most frames.")
    f = np.arange(len(drift))
    if "drift" in t:
        err = cd.drift_error(drift, t["drift"][: len(drift)])
        res.metric("Error vs true drift", err, "nm", "RMS of estimated minus simulated drift (constant offset "
                   "removed).")
    series = [line(f, drift[:, 0], "x (estimated)", "var(--accent)"),
              line(f, drift[:, 1], "y (estimated)", "var(--accent3)")]
    if "drift" in t:
        tr = t["drift"] - (t["drift"] - drift).mean(axis=0)
        series += [line(f, tr[:, 0], "x (true)", "var(--accent)", dash=True),
                   line(f, tr[:, 1], "y (true)", "var(--accent3)", dash=True)]
    if method == "rcc":
        series.append({"name": "segment estimates", "x": np.r_[info["segment_frames"], info["segment_frames"]],
                       "y": np.r_[info["segment_drift"][:, 0], info["segment_drift"][:, 1]], "kind": "scatter",
                       "color": "var(--accent2)"})
    res.plot("Drift trajectory", series, "frame", "drift (nm)")
    box = (df["x"].min(), df["y"].min(), df["x"].max(), df["y"].max())
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    zoom = (cx - 1000, cy - 1000, cx + 1000, cy + 1000)
    before, _, _ = locs_image(df, px=5, box=zoom)
    after, _, _ = locs_image(corr, px=5, box=zoom)
    res.image("Before (2 um zoom)", before, "Drift smears every structure along the drift path.", cmap="fire")
    res.image("After (2 um zoom)", after, "Same region after subtracting the estimated drift.", cmap="fire")
    step = max(1, len(drift) // 400)
    res.table("Drift per frame (nm)", ["frame", "dx", "dy"],
              np.column_stack([f[::step], drift[::step, 0].round(2), drift[::step, 1].round(2)]))
    res.note("The corrected table (input minus drift[frame]) is what later steps should use. Drift is defined "
             "relative to the first frame.")
    return res


def _demo_merge():
    df, dr, _ = _filament_data()
    d = df[df["emitter"] >= 0]
    d = d.assign(x=d["x"] - dr[d["frame"], 0], y=d["y"] - dr[d["frame"], 1])
    return {"locs": d.reset_index(drop=True)}


def true_bursts(df) -> int:
    """Number of runs of consecutive frames per true emitter (one run = one blink)."""
    n = 0
    for _, g in df.groupby("emitter"):
        f = np.sort(g["frame"].to_numpy())
        n += 1 + int(np.sum(np.diff(f) > 1))
    return n


def _run_merge(data, max_dist, max_gap):
    df, t = unpack(data, "locs")
    need_cols(df, ["frame", "x", "y"], "localisation table")
    merged, g = merge_blinks(df, max_dist, max_gap)
    res = Result(title="Merging blinks")
    res.metric("Localisations in", len(df), help="Input localisations.")
    res.metric("Merged localisations", len(merged), help="After joining the same molecule in consecutive frames.")
    res.metric("Mean frames per event", float(merged["n_frames"].mean()), help="Average on-time of a merged blink.")
    if "emitter" in df:
        nb = true_bursts(df)
        res.metric("True blink events", nb, help="Runs of consecutive frames per simulated molecule.")
        pure = pd.Series(df["emitter"].to_numpy()).groupby(g).nunique()
        res.metric("Purity", float((pure == 1).mean()), help="Fraction of merged events whose localisations all "
                   "come from one molecule (1 = no wrong merges).")
        res.metric("Count error", (len(merged) - nb) / nb, help="(merged - true events) / true events. Positive = "
                   "blinks split, negative = different molecules merged.")
    if "precision" in df and "precision" in merged:
        s1, _ = hist_series(df["precision"], 40, "before", rng=(0, 20))
        s2, _ = hist_series(merged["precision"], 40, "after merging", rng=(0, 20))
        res.plot("Precision before and after", [s1, s2], "precision (nm)", "count",
                 caption="Merging averages photons over the blink, so each merged localisation is more precise.")
    s, _ = hist_series(merged["n_frames"], np.arange(0.5, 15.5, 1), "events")
    res.plot("Frames per merged event", [s], "frames", "events")
    cols = [c for c in ["frame", "x", "y", "photons", "precision", "n_frames", "last_frame"] if c in merged]
    res.table("Merged localisations", cols, merged[cols].round(2).to_numpy())
    res.note("Set `max_dist` to about 3 x the localisation precision. Too large merges neighbouring molecules that "
             "blink at the same time; too small leaves blinks split and over-counts molecules.")
    return res


def _demo_render():
    df, dr, em = _filament_data()
    d = df.assign(x=df["x"] - dr[df["frame"], 0], y=df["y"] - dr[df["frame"], 1])
    return {"locs": d, "emitters": em}


def _run_render(data, method, px, sigma, zoom):
    df, t = unpack(data, "locs")
    need_cols(df, ["x", "y"], "localisation table")
    box = (df["x"].min(), df["y"].min(), df["x"].max(), df["y"].max())
    side = max(box[2] - box[0], box[3] - box[1])
    px_full = max(px, side / 512)
    res = Result(title="Super-resolution rendering")
    use_prec = sigma <= 0 and "precision" in df
    s = None if use_prec else max(sigma, px_full / 2)
    if method == "histogram":
        from ..core_render import render_hist
        full = render_hist(df["x"], df["y"], px_full, box)
    else:
        full, _, _ = locs_image(df, px=px_full, box=box, sigma=s)
    res.metric("Localisations", len(df), help="Rendered localisations.")
    res.metric("Pixel (full view)", px_full, "nm", "Raised automatically so the full view is at most 512 px.")
    res.image("Full field", full, f"{method} rendering, {px_full:.1f} nm pixels.", cmap="fire")
    cx, cy = 0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3])
    zb = (cx - zoom / 2, cy - zoom / 2, cx + zoom / 2, cy + zoom / 2)
    zpx = max(px, zoom / 512)
    if method == "histogram":
        from ..core_render import render_hist
        zi = render_hist(df["x"], df["y"], zpx, zb)
    else:
        zi, _, _ = locs_image(df, px=zpx, box=zb, sigma=None if use_prec else max(sigma, zpx / 2))
    res.image(f"Zoom ({zoom / 1000:g} um, centre)", zi, f"{zpx:g} nm pixels.", cmap="fire")
    if "emitters" in t:
        em = pd.DataFrame(t["emitters"], columns=["x", "y"])
        tz, _, _ = locs_image(em, px=zpx, box=zb, sigma=zpx / 2)
        res.image("Ground truth (zoom)", tz, "Positions of the simulated molecules.", cmap="gray")
    if "precision" in df:
        sh, _ = hist_series(df["precision"], 40, "localisations", rng=(0, 30))
        res.plot("Localisation precision", [sh], "precision (nm)", "count")
    res.note("Histogram rendering counts localisations per pixel (choose the pixel ~ precision / 2). Gaussian "
             "rendering draws each localisation as a spot whose width is its own precision, which shows how certain "
             "each position is and avoids the speckle of sparse histograms.")
    return res


register(Tool(
    id="drift_correct", title="Drift correction (RCC / fiducials)", area="Post-processing", level="routine",
    summary="Estimate and remove stage drift from a localisation table by redundant cross-correlation or fiducials.",
    help="""**What it does.** Measures how the sample moved during the acquisition (often 50-500 nm over minutes) and
subtracts it, so localisations of the same molecule from early and late frames line up again.

**When to use it.** Every SMLM acquisition longer than a few seconds, before rendering, clustering or FRC.

**How it works.** *RCC* (Wang et al. 2014): the frames are split into `n_segments` time segments; each segment is
rendered as an image; the shift between EVERY pair of segments is measured from the peak of their cross-correlation
(sub-pixel by a log-parabola fit). The pair shifts r_ij = d_j - d_i over-determine the segment drifts d, which are
solved by least squares; pairs disagreeing by > 30 nm are rejected and the system re-solved; a cubic spline
interpolates to every frame. *Fiducials*: bright markers present in most frames are found, their tracks
(minus their mean) averaged and smoothed.

**Pitfalls.** RCC needs enough localisations per segment to form a recognisable image (fewer segments for sparse
data) and cannot follow drift faster than the segment length. Featureless or periodic samples can mislead
cross-correlation. Fiducials that bleach or move with the cell give wrong drift.

**On the demo data.** 5000 frames of filaments with a smooth simulated drift of ~140 x 105 nm: RCC recovers it to
about 1-2 nm RMS; three fiducial beads give a similar answer with `method = fiducial`.""",
    input_kind="locs", run=_run_drift, demo=_demo_drift, input_help=LOCS_HELP,
    params=[Param("method", "Method", "choice", "rcc", "rcc = redundant cross-correlation of the structure itself; "
                  "fiducial = track bright markers present in most frames.", choices=["rcc", "fiducial"]),
            Param("n_segments", "Time segments", "int", 10, "RCC: number of time blocks. More follows faster drift "
                  "but each block has fewer localisations.", 3, 50, 1),
            Param("px", "Correlation pixel", "float", 30.0, "RCC: pixel size of the segment images. About 2-3 x the "
                  "localisation precision.", 5, 200, 1, unit="nm"),
            Param("min_fraction", "Fiducial presence", "float", 0.8, "Fiducial: minimum fraction of frames in which "
                  "a marker must be found.", 0.2, 1.0, 0.05)],
    references=["Wang Y., Schnitzbauer J., Hu Z., Li X., Cheng Y., Huang Z.-L., Huang B. (2014) Localization events-"
                "based sample drift correction for localization microscopy with redundant cross-correlation "
                "algorithm. Opt Express 22:15982-15991.",
                "Mlodzianoski M.J. et al. (2011) Sample drift correction in 3D fluorescence photoactivation "
                "localization microscopy. Opt Express 19:15009-15019."],
    tags=["drift", "RCC", "fiducial"],
))

register(Tool(
    id="merge_blinks", title="Merge blinks", area="Post-processing", level="routine",
    summary="Join localisations of the same molecule in consecutive frames into one, more precise localisation.",
    help="""**What it does.** A fluorophore usually stays on for several frames, giving several localisations of the
same molecule. Merging them gives one localisation per blink with the photons pooled.

**When to use it.** Before counting molecules or clustering (repeated localisations look like clusters), and to
improve precision for rendering.

**How it works.** Localisations are linked frame to frame with a linear assignment (Hungarian algorithm) within
`max_dist`, allowing `max_gap` dark frames. Each linked group becomes one localisation at the photon-weighted mean
position, with summed photons and precision `1 / sqrt(sum 1/p_i^2)`.

**Pitfalls.** Merging does not remove repeated blinks of the same molecule after long dark periods (those are what
qPAINT and the pair-correlation blinking term measure). A large `max_dist` or `max_gap` merges nearby molecules,
especially in dense labelling.

**On the demo data.** Drift-free localisations of filaments with known molecule identities; the tool reports how many
true blink events there were and the purity of the merged groups.""",
    input_kind="locs", run=_run_merge, demo=_demo_merge, input_help=LOCS_HELP,
    params=[Param("max_dist", "Max distance", "float", 30.0, "Largest distance between localisations of the same "
                  "blink in consecutive frames (~3 x precision).", 1, 500, 1, unit="nm"),
            Param("max_gap", "Max dark frames", "int", 1, "Frames a molecule may be missed inside one blink.",
                  0, 20, 1)],
    references=["Annibale P., Vanni S., Scarselli M., Rothlisberger U., Radenovic A. (2011) Quantitative photo "
                "activated localization microscopy: unraveling the effects of photoblinking. PLoS One 6:e22678.",
                "Jaqaman K. et al. (2008) Robust single-particle tracking in live-cell time-lapse sequences. Nat "
                "Methods 5:695-702."],
    tags=["blinking", "grouping"],
))

register(Tool(
    id="render", title="Super-resolution rendering", area="Post-processing", level="routine",
    summary="Turn a localisation table into an image: 2-D histogram or Gaussians sized by each precision.",
    help="""**What it does.** Draws the super-resolution image from localisations, with a full view and a zoom.

**When to use it.** To look at your data, make figures, and as input to image-based measurements.

**How it works.** *Histogram*: counts per pixel. *Gaussian*: each localisation is a unit-area Gaussian whose SD is its
own precision (or a fixed `sigma`). For speed, localisations are grouped into precision bins and each bin's histogram
is blurred once.

**Pitfalls.** The rendering is not the data: pixel size and blur change what looks resolved. Do not render with a
blur smaller than the real precision, and report the pixel size. Repeated blinks make single molecules look like
clusters.

**On the demo data.** Drift-corrected filaments (1200 photons median, ~5 nm precision), with the true molecule
positions shown for comparison.""",
    input_kind="locs", run=_run_render, demo=_demo_render, input_help=LOCS_HELP,
    params=[Param("method", "Method", "choice", "gaussian", "gaussian = each localisation as a blurred spot; "
                  "histogram = counts per pixel.", choices=["gaussian", "histogram"]),
            Param("px", "Pixel size", "float", 5.0, "Super-resolution pixel (the full view is limited to 512 px).",
                  1, 200, 0.5, unit="nm"),
            Param("sigma", "Blur", "float", 0.0, "Gaussian SD; 0 = use each localisation's precision column.", 0,
                  100, 0.5, unit="nm"),
            Param("zoom", "Zoom size", "float", 1500.0, "Side of the zoomed region at the centre.", 200, 20000, 50,
                  unit="nm")],
    references=["Baddeley D., Cannell M.B., Soeller C. (2010) Visualization of localization microscopy data. "
                "Microsc Microanal 16:64-72."],
    tags=["rendering", "visualisation"],
))
