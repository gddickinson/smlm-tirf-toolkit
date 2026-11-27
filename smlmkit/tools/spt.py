"""Single-particle tracking: linking detections into tracks, MSD analysis and jump-distance populations."""
from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd

from .. import core_spt as sp
from .. import synth_spt
from ..core_link import link_scores, link_tracks
from ..registry import Param, Tool, register
from ..results import Result
from .common import draw_tracks, hist_series, line, need_cols, unpack

TRACKS_HELP = ("CSV of tracks: columns track, frame, x, y with positions in um (headers like 'TRACK_ID', 'x [nm]' "
               "are recognised; nm and px units in brackets are converted to um or left as is).")
DET_HELP = ("CSV of detections: columns frame, x, y in um (e.g. a localisation table converted to um; 'x [nm]' "
            "headers are converted automatically).")
DT = Param("dt", "Frame interval", "float", 0.02, "Time between frames (exposure + any dead time).", 1e-4, 100,
           0.001, unit="s")


def rgb_labels(img, colours):
    """Integer image -> RGB with fixed colours per value (0 = black)."""
    pal = np.array([(0, 0, 0)] + [tuple(int(c[i:i + 2], 16) for i in (1, 3, 5)) for c in colours], np.uint8)
    return pal[np.clip(img, 0, len(pal) - 1)]


@cache
def _link_data(seed=4):
    rng = np.random.default_rng(seed)
    n, T = 80, 100
    D = rng.choice([0.05, 0.2, 0.5], n)
    parts = []
    for k in range(n):
        L = int(rng.integers(20, 80))
        start = int(rng.integers(0, T - L))
        tr = synth_spt.brownian(1, L, D=D[k], dt=0.05, sigma=0.02, seed=seed * 1000 + k)
        parts.append(tr.assign(track=k, frame=tr["frame"] + start))
    tracks = pd.concat(parts, ignore_index=True)
    det = synth_spt.detections(tracks, p_miss=0.05, n_false=150, seed=seed)
    return det, tracks


def _demo_link():
    det, tracks = _link_data()
    return {"det": det, "tracks": tracks}


def _run_link(data, max_dist, max_gap, min_length):
    det, t = unpack(data, "det")
    need_cols(det, ["frame", "x", "y"], "detection table")
    ids = link_tracks(det["frame"].to_numpy(), det[["x", "y"]].to_numpy(), max_dist, max_gap)
    out = det.assign(track=ids)
    size = out.groupby("track")["frame"].transform("size")
    kept = out[size >= min_length]
    res = Result(title="Particle linking")
    res.metric("Detections", len(det), help="Input detections.")
    res.metric("Tracks", int(kept["track"].nunique()), help=f"Tracks with >= {min_length} detections.")
    res.metric("Mean track length", float(kept.groupby("track").size().mean()) if len(kept) else 0,
               "frames", "Detections per kept track.")
    if "true_id" in det:
        sc = link_scores(ids, det["true_id"].to_numpy(), det["frame"].to_numpy())
        res.metric("Link precision", sc["precision"], help="Fraction of links joining consecutive detections of the "
                   "same simulated particle.")
        res.metric("Link recall", sc["recall"], help="Fraction of true links recovered (gaps from missed detections "
                   "must be closed).")
        res.metric("True particles", int(det.loc[det["true_id"] >= 0, "true_id"].nunique()), help="In the simulation.")
    if len(kept):
        img, _, _ = draw_tracks(kept)
        from ..render import label_colours
        res.image("Linked tracks", label_colours(int(img.max()))[img], "Each colour is one track.")
        s1, _ = hist_series(kept.groupby("track").size(), np.arange(0, 105, 5), "found")
        series = [s1]
        if "tracks" in t:
            s2, _ = hist_series(t["tracks"].groupby("track").size(), np.arange(0, 105, 5), "true")
            series.append(s2)
        res.plot("Track lengths", series, "detections per track", "tracks")
        res.table("Linked detections", ["track", "frame", "x", "y"], kept[["track", "frame", "x", "y"]].round(4)
                  .to_numpy())
    res.note("Set max_dist to ~3-4 x the typical step (sqrt(4 D dt)) of the fastest particles but below the typical "
             "distance between particles. Gap closing joins track ends to starts up to max_gap frames later, with the "
             "search radius growing as sqrt(gap) as expected for diffusion.")
    return res


@cache
def _msd_data():
    return synth_spt.brownian(80, 100, D=0.5, dt=0.02, sigma=0.03, seed=1)


def _demo_msd():
    return {"tracks": _msd_data(), "D": 0.5, "sigma": 0.03}


def _run_msd(data, dt, max_lag, n_fit, min_length, t_exp):
    df, t = unpack(data, "tracks")
    need_cols(df, ["track", "frame", "x", "y"], "track table")
    tracks = {k: v for k, v in sp.track_arrays(df).items() if len(v[0]) >= min_length}
    if not tracks:
        raise ValueError(f"no track has >= {min_length} points")
    m, se, cnt = sp.ensemble_msd(tracks, max_lag)
    lag_t = np.arange(1, max_lag + 1) * dt
    lin = sp.fit_msd_linear(lag_t, m, n_fit, t_exp * dt, w=cnt)
    an = sp.fit_msd_anomalous(lag_t, m, min(max_lag, max(n_fit * 3, 10)))
    per = []
    for k, (f, xy) in tracks.items():
        mk, ck = sp.msd_track(f, xy, n_fit)
        per.append((k, len(f), sp.fit_msd_linear(lag_t, mk, n_fit, t_exp * dt)["D"]))
    perD = np.array([p[2] for p in per])
    res = Result(title="Mean squared displacement")
    res.metric("D (ensemble)", lin["D"], "um^2/s", f"From a linear fit of the first {n_fit} MSD points: "
               "MSD = 4 D t + offset.")
    res.metric("Localisation error", lin["sigma"], "um", "From the offset: sigma^2 = (offset + 4/3 D t_exp) / 4.")
    res.metric("Anomalous exponent alpha", an["alpha"], help="MSD = 4 D_alpha t^alpha + c. 1 = free diffusion, < 1 "
               "sub-diffusion (crowding, confinement), > 1 directed motion.")
    res.metric("Median per-track D", float(np.nanmedian(perD)), "um^2/s", "Each track fitted separately.")
    res.metric("Tracks", len(tracks), help=f">= {min_length} points.")
    if "D" in t:
        res.metric("Error in D", (lin["D"] - t["D"]) / t["D"], help=f"Relative to the simulated D = {t['D']}.")
    res.plot("Ensemble MSD", [
        {"name": "MSD +- SEM", "x": lag_t, "y": m, "err": se, "kind": "scatter"},
        line(lag_t, 4 * lin["D"] * lag_t + lin["offset"], f"linear fit, D = {lin['D']:.3g}"),
        line(lag_t, 4 * an["D_alpha"] * lag_t ** an["alpha"] + an["offset"], f"anomalous fit, alpha = "
             f"{an['alpha']:.2f}", dash=True)], "lag time (s)", "MSD (um^2)",
        caption=f"Linear fit on the first {n_fit} lags (later lags have fewer, correlated pairs).")
    s, _ = hist_series(perD, 30, "tracks")
    res.plot("Per-track diffusion coefficients", [s], "D (um^2/s)", "tracks",
             caption="The spread comes from the few steps per track, even when every particle has the same D.")
    res.table("MSD", ["lag (s)", "MSD (um^2)", "SEM", "pairs"], np.column_stack([lag_t, m, se, cnt]))
    res.table("Per track", ["track", "points", "D (um^2/s)"], per)
    res.note("Use few lag points for D (Michalet 2010: 2-4 when localisation error is small relative to D dt). "
             "A negative offset usually means motion blur exceeds localisation error. An alpha < 1 can also come "
             "from mixing fast and slow particles or from confinement; check per-track values and jump distances.")
    return res


@cache
def _jump_data():
    a = synth_spt.brownian(60, 100, 0.05, 0.02, 0.02, seed=3)
    b = synth_spt.brownian(90, 100, 1.0, 0.02, 0.02, seed=4)
    return pd.concat([a, b.assign(track=b["track"] + 1000)], ignore_index=True)


def _demo_jump():
    return {"tracks": _jump_data(), "D_true": (0.05, 1.0), "f_true": (0.4, 0.6)}


def _run_jump(data, dt, lag, n_pop, sigma):
    df, t = unpack(data, "tracks")
    need_cols(df, ["track", "frame", "x", "y"], "track table")
    r = sp.jump_lengths(sp.track_arrays(df), lag)
    fits = {k: sp.fit_jumps(r, k, lag * dt, sigma) for k in (1, 2, 3) if len(r) >= 10 * k}
    if not fits:
        raise ValueError("too few jumps for a fit")
    k = min(fits, key=lambda q: fits[q]["bic"]) if n_pop == "auto" else int(n_pop)
    if k not in fits:
        raise ValueError(f"too few jumps for {k} populations")
    f = fits[k]
    res = Result(title="Jump-distance analysis")
    res.metric("Populations", k, help="Chosen by BIC (lowest wins) when set to auto.")
    for i in range(k):
        res.metric(f"D{i + 1}", f["D"][i], "um^2/s", f"Diffusion coefficient of population {i + 1} (corrected for "
                   "the localisation error parameter).")
        res.metric(f"Fraction {i + 1}", f["frac"][i], help=f"Fraction of jumps from population {i + 1}.")
    if "D_true" in t:
        res.metric("Simulated D / fractions", f"{t['D_true']} / {t['f_true']}", help="Ground truth of the demo.")
    res.metric("Jumps", f["n"], help=f"Displacements over {lag} frame(s).")
    s, e = hist_series(r, 60, "jumps", density=True)
    rr = np.linspace(1e-4, e[-1], 300)
    comp = sp.jump_pdf(rr, f["frac"], f["s"])
    series = [s, line(rr, comp.sum(axis=1), f"{k}-population fit", "var(--accent2)")]
    if k > 1:
        series += [line(rr, comp[:, i], f"population {i + 1}", dash=True) for i in range(k)]
    res.plot("Jump-length distribution", series, f"jump length over {lag * dt:g} s (um)", "probability density",
             caption="p(r) = sum f_i r / (2 s_i) exp(-r^2 / (4 s_i)), s_i = D_i t + sigma^2.")
    rs = np.sort(r)
    cdf_fit = 1 - (f["frac"][None] * np.exp(-rs[:, None] ** 2 / (4 * f["s"][None]))).sum(axis=1)
    step = max(1, len(rs) // 400)
    res.plot("Cumulative distribution", [line(rs[::step], (np.arange(1, len(rs) + 1) / len(rs))[::step], "data",
                                              kind="step"), line(rs[::step], cdf_fit[::step], "fit", dash=True)],
             "jump length (um)", "P(jump <= r)")
    res.table("Model comparison", ["populations", "D (um^2/s)", "fractions", "log L", "BIC"],
              [[q, ", ".join(f"{d:.4g}" for d in fits[q]["D"]), ", ".join(f"{x:.3f}" for x in fits[q]["frac"]),
                fits[q]["loglik"], fits[q]["bic"]] for q in fits])
    res.note("Jump-distance analysis separates populations that an averaged MSD would blend. It assumes each "
             "population is freely diffusing over the lag; fast particles leaving the focal plane or the tracking "
             "radius are under-represented, biasing the fast fraction low.")
    return res


register(Tool(
    id="link_tracks", title="Particle linking (LAP)", area="Single-particle tracking", level="routine",
    summary="Link detections frame to frame with the Hungarian algorithm, then close gaps from missed detections.",
    help="""**What it does.** Turns per-frame detections into trajectories, the input to every diffusion analysis.

**When to use it.** sptPALM, quantum-dot or HaloTag tracking, after localisation of every frame.

**How it works.** Two linear-assignment (LAP) steps after Jaqaman et al. (2008). (1) Frame to frame: detections in
consecutive frames are matched by minimising the total squared displacement with the Hungarian algorithm, with links
longer than `max_dist` forbidden; every detection may instead start or end a track at a cost just above the gate.
(2) Gap closing: track ends are matched to track starts 2..max_gap+1 frames later, with cost d^2 / gap and the gate
growing as max_dist sqrt(gap).

**Pitfalls.** If particles come closer than their step size, identities swap: lower density or shorter frame
interval. Too large `max_dist` links noise and neighbours; too small breaks fast tracks. Merging and splitting
(e.g. dimerisation) are not modelled.

**On the demo data.** 80 particles (D = 0.05, 0.2 or 0.5 um^2/s, 50 ms frames) entering and leaving over 100 frames,
5 % missed detections and 150 false positives; link precision and recall are measured against the true identities.""",
    input_kind="tracks", run=_run_link, demo=_demo_link, input_help=DET_HELP,
    params=[Param("max_dist", "Max step", "float", 0.8, "Largest displacement between consecutive frames; ~3-4 x the "
                  "typical step of the fastest particles.", 0.001, 100, 0.01, unit="um"),
            Param("max_gap", "Max gap", "int", 2, "Frames a particle may be missed and still be joined.", 0, 20, 1,
                  unit="frames"),
            Param("min_length", "Min track length", "int", 5, "Shorter tracks are dropped from the output.", 1, 1000,
                  1, unit="points")],
    references=["Jaqaman K., Loerke D., Mettlen M., Kuwata H., Grinstein S., Schmid S.L., Danuser G. (2008) Robust "
                "single-particle tracking in live-cell time-lapse sequences. Nat Methods 5:695-702.",
                "Kuhn H.W. (1955) The Hungarian method for the assignment problem. Nav Res Logist Q 2:83-97."],
    tags=["tracking", "LAP", "Hungarian"],
))

register(Tool(
    id="msd", title="MSD analysis", area="Single-particle tracking", level="routine",
    summary="Mean squared displacement: diffusion coefficient, localisation error and anomalous exponent.",
    help="""**What it does.** Measures how far particles move on average as a function of time lag, the basic
quantity for diffusion coefficients and modes of motion.

**When to use it.** Any tracking experiment: membrane receptors, ion channels, vesicles, chromatin loci.

**How it works.** For each track the time-averaged `MSD(n dt) = < |r(t + n dt) - r(t)|^2 >` over all pairs (gaps
skipped); the ensemble MSD is pair-weighted. A linear fit of the first `n_fit` points gives
`MSD = 4 D t + 4 sigma^2 - (4/3) D t_exp` (2-D, Michalet 2010), so the offset gives the localisation error sigma when
the exposure t_exp is known. `MSD = 4 D_alpha t^alpha + c` gives the anomalous exponent.

**Pitfalls.** Long lags have few, correlated pairs: fitting all lags biases D. Short tracks give very noisy per-track
D. Localisation error and motion blur bend the first points. Heterogeneous populations produce apparent
sub-diffusion in the ensemble.

**On the demo data.** 80 tracks of 100 points, D = 0.5 um^2/s, 20 ms frames, 30 nm localisation error: the fitted D
is 0.475 (5 % low, within the sampling error of 80 tracks) and alpha = 1.01.""",
    input_kind="tracks", run=_run_msd, demo=_demo_msd, input_help=TRACKS_HELP,
    params=[DT,
            Param("max_lag", "Max lag", "int", 20, "Largest lag (frames) computed and plotted.", 2, 1000, 1,
                  unit="frames"),
            Param("n_fit", "Fit points", "int", 4, "Lags used for the linear fit of D (2-4 recommended).", 2, 100, 1),
            Param("min_length", "Min track length", "int", 10, "Shorter tracks are ignored.", 3, 10000, 1,
                  unit="points"),
            Param("t_exp", "Exposure fraction", "float", 0.0, "Exposure time as a fraction of dt for the motion-blur "
                  "correction of sigma (0 = ignore blur, 1 = continuous exposure).", 0, 1, 0.05)],
    references=["Qian H., Sheetz M.P., Elson E.L. (1991) Single particle tracking. Analysis of diffusion and flow in "
                "two-dimensional systems. Biophys J 60:910-921.",
                "Michalet X. (2010) Mean square displacement analysis of single-particle trajectories with "
                "localization error: Brownian motion in an isotropic medium. Phys Rev E 82:041914."],
    tags=["MSD", "diffusion", "anomalous"],
))

register(Tool(
    id="jump_distance", title="Jump-distance populations", area="Single-particle tracking", level="routine",
    summary="Fit the distribution of step lengths with 1-3 diffusing populations (maximum likelihood, BIC).",
    help="""**What it does.** Separates mobile and immobile (or fast and slow) molecules and their fractions from the
distribution of single-step displacements, which works even for short tracks.

**When to use it.** sptPALM with many short tracks; bound vs free transcription factors; channels in and out of
clusters.

**How it works.** For 2-D diffusion with coefficient D and localisation error sigma, a jump over time t has
length density `r / (2 s) exp(-r^2 / (4 s))`, `s = D t + sigma^2`. A mixture of 1-3 such populations is fitted to all
jump lengths by expectation-maximisation (maximum likelihood, no histogram binning); the number of populations is
chosen by the Bayesian information criterion.

**Pitfalls.** Populations with D values closer than ~3-fold are hard to separate. Particles that switch state within
the lag blur the components (see the HMM tool). Fast particles leaving the focal plane are under-counted (Hansen et al.
2018 correct for this). Set sigma to the localisation error or D of immobile molecules is overestimated.

**On the demo data.** 60 slow (D = 0.05) and 90 fast (D = 1.0 um^2/s) tracks: BIC selects two populations and
recovers both D values and the 40/60 fractions.""",
    input_kind="tracks", run=_run_jump, demo=_demo_jump, input_help=TRACKS_HELP,
    params=[DT,
            Param("lag", "Lag", "int", 1, "Frames per jump.", 1, 50, 1, unit="frames"),
            Param("n_pop", "Populations", "choice", "auto", "Number of diffusing populations; auto = lowest BIC.",
                  choices=["auto", "1", "2", "3"]),
            Param("sigma", "Localisation error", "float", 0.02, "Per-axis localisation error subtracted as sigma^2 "
                  "(0 = report apparent D).", 0, 1, 0.001, unit="um")],
    references=["Schutz G.J., Schindler H., Schmidt T. (1997) Single-molecule microscopy on model membranes reveals "
                "anomalous diffusion. Biophys J 73:1073-1080.",
                "Weimann L. et al. (2013) A quantitative comparison of single-dye tracking analysis tools using Monte "
                "Carlo simulations. PLoS One 8:e64287."],
    tags=["jump distance", "populations", "sptPALM"],
))
