"""Diffusive states within tracks (hidden Markov model) and motion classification with confinement radius (MSS)."""
from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd

from .. import core_hmm as hm
from .. import core_spt as sp
from .. import synth_spt
from ..registry import Param, Tool, register
from ..results import Result
from .common import draw_tracks, hist_series, line, need_cols, unpack
from .spt import DT, TRACKS_HELP, rgb_labels

STATE_COLOURS = ["#3ee8ff", "#ff3fa4", "#ffd23f"]


@cache
def _hmm_data():
    return synth_spt.switching(60, 150, D=(0.05, 0.8), P=((0.95, 0.05), (0.1, 0.9)), dt=0.02, sigma=0.02, seed=1)


def _demo_hmm():
    return {"tracks": _hmm_data(), "D": (0.05, 0.8), "P": ((0.95, 0.05), (0.1, 0.9))}


def _run_hmm(data, dt, sigma, n_states):
    df, t = unpack(data, "tracks")
    need_cols(df, ["track", "frame", "x", "y"], "track table")
    steps = hm.steps_by_track(df)
    ks = (1, 2, 3) if n_states == "auto" else (int(n_states),)
    models = {k: hm.fit_hmm(steps, k, dt, sigma) for k in ks}
    k = min(models, key=lambda q: models[q]["bic"])
    m = models[k]
    res = Result(title="Diffusion-state HMM")
    res.metric("States", k, help="Chosen by BIC (lowest wins) when set to auto.")
    dwell = hm.dwell_times(m["P"], dt)
    for i in range(k):
        res.metric(f"D state {i + 1}", m["D"][i], "um^2/s", "Diffusion coefficient of this hidden state.")
        res.metric(f"Dwell state {i + 1}", dwell[i], "s", "Mean time spent in the state before switching, "
                   "dt / (1 - P_ii).")
    paths, acc = [], []
    for (tid, g), r in zip(df.sort_values(["track", "frame"]).groupby("track"), steps):
        p = hm.viterbi(r, m)
        paths.append(np.r_[p[0], p])
        if "state" in g and len(g) == len(p) + 1 and k == len(np.unique(g["state"])):
            acc.append(np.mean(p == g["state"].to_numpy()[1:]))
    if acc:
        res.metric("State accuracy", float(np.mean(acc)), help="Fraction of steps whose Viterbi state equals the "
                   "simulated state.")
    if "D" in t:
        res.metric("Simulated D", ", ".join(str(d) for d in t["D"]), "um^2/s", "Ground truth.")
    res.table("Transition probabilities per frame", ["from \\ to"] + [f"state {j + 1}" for j in range(k)],
              [[f"state {i + 1}"] + list(np.round(m["P"][i], 4)) for i in range(k)])
    res.table("Model comparison", ["states", "D (um^2/s)", "log L", "BIC"],
              [[q, ", ".join(f"{d:.4g}" for d in models[q]["D"]), models[q]["loglik"], models[q]["bic"]]
               for q in models])
    lab = df.sort_values(["track", "frame"]).copy()
    if len(paths) == lab["track"].nunique() and sum(len(p) for p in paths) == len(lab):
        lab["vstate"] = np.concatenate(paths)
        img, _, _ = draw_tracks(lab, "vstate")
        res.image("Tracks coloured by state", rgb_labels(img, STATE_COLOURS[:k]),
                  "State 1 (slowest) cyan, state 2 magenta, state 3 yellow.")
        g0 = lab[lab["track"] == lab.groupby("track").size().idxmax()]
        r0 = np.r_[np.nan, np.hypot(*np.diff(g0[["x", "y"]].to_numpy(), axis=0).T)]
        res.plot("Step lengths and states (longest track)", [
            line(g0["frame"], r0, "step length (um)", "var(--mute)"),
            line(g0["frame"], np.sqrt(2 * m["v"][g0["vstate"].to_numpy()]) * 1.25, "state (expected step)",
                 "var(--accent2)", kind="step")], "frame", "um")
    res.note("Each step's length is explained by one hidden state with its own D; states switch with fixed "
             "probabilities per frame (a Markov chain). Baum-Welch finds the parameters, Viterbi the most likely "
             "state sequence. State changes shorter than ~3 frames are hard to detect.")
    return res


@cache
def _motion_data():
    a = synth_spt.brownian(40, 100, D=0.3, dt=0.02, sigma=0.02, seed=7).assign(motion="free")
    b = synth_spt.confined(40, 100, D=0.3, R=0.2, dt=0.02, sigma=0.02, seed=5).assign(motion="confined")
    c = synth_spt.directed(40, 100, D=0.05, v=2.0, dt=0.02, sigma=0.02, seed=6).assign(motion="directed")
    b["track"] += 1000
    c["track"] += 2000
    return pd.concat([a, b, c], ignore_index=True)


def _demo_motion():
    return {"tracks": _motion_data(), "R": 0.2}


def classify(s, low, high):
    return "confined" if s < low else ("directed" if s > high else "free")


def _run_motion(data, dt, low, high, min_length):
    df, t = unpack(data, "tracks")
    need_cols(df, ["track", "frame", "x", "y"], "track table")
    rows = []
    for k, (f, xy) in sp.track_arrays(df).items():
        if len(f) < min_length:
            continue
        s = sp.mss_slope(f, xy)
        cls = classify(s, low, high)
        R = np.nan
        if cls == "confined":
            mk, _ = sp.msd_track(f, xy, max(4, len(f) // 3))
            R = sp.fit_msd_confined(np.arange(1, len(mk) + 1) * dt, mk)["R"]
        rows.append((k, len(f), s, cls, R))
    if not rows:
        raise ValueError(f"no track has >= {min_length} points")
    tab = pd.DataFrame(rows, columns=["track", "points", "S_MSS", "class", "R_um"])
    res = Result(title="Motion classification (MSS)")
    for c in ("free", "confined", "directed"):
        res.metric(c.capitalize(), float((tab["class"] == c).mean()), help=f"Fraction of tracks classified {c}.")
    res.metric("Median confinement radius", float(tab["R_um"].median()), "um", "From MSD = R^2 (1 - exp(-4 D t / "
               "R^2)) + c fitted to each confined track.")
    if "motion" in df:
        truth = df.groupby("track")["motion"].first()
        tab["true"] = truth.loc[tab["track"]].to_numpy()
        res.metric("Classification accuracy", float((tab["class"] == tab["true"]).mean()), help="Against the "
                   "simulated motion type.")
        if "R" in t:
            res.metric("Simulated radius", t["R"], "um", "Radius of the reflecting disc in the simulation.")
        series = [hist_series(tab.loc[tab["true"] == c, "S_MSS"], 30, f"true {c}", rng=(-0.05, 1.0))[0]
                  for c in ("confined", "free", "directed")]
    else:
        series = [hist_series(tab["S_MSS"], 30, "tracks", rng=(-0.05, 1.0))[0]]
    series += [line([low, low], [0, 10], "confined | free", "var(--warn)", dash=True),
               line([high, high], [0, 10], "free | directed", "var(--warn)", dash=True)]
    res.plot("Moment scaling spectrum slope", series, "S_MSS", "tracks",
             caption="0.5 = free diffusion; lower = confined or sub-diffusive; higher = directed.")
    lab = df.merge(tab[["track", "class"]], on="track")
    lab["cid"] = lab["class"].map({"confined": 0, "free": 1, "directed": 2})
    img, _, _ = draw_tracks(lab, "cid")
    res.image("Tracks by class", rgb_labels(img, ["#3ee8ff", "#c6d4ee", "#ff3fa4"]),
              "Cyan confined, grey free, magenta directed.")
    conf = tab[tab["class"] == "confined"]
    if len(conf):
        k = int(conf["track"].iloc[0])
        f, xy = sp.track_arrays(df[df["track"] == k])[k]
        mk, _ = sp.msd_track(f, xy, max(4, len(f) // 3))
        tt = np.arange(1, len(mk) + 1) * dt
        fc = sp.fit_msd_confined(tt, mk)
        res.plot(f"MSD of confined track {k}", [
            {"name": "MSD", "x": tt, "y": mk, "kind": "scatter"},
            line(tt, fc["R"] ** 2 * (1 - np.exp(-4 * fc["D"] * tt / fc["R"] ** 2)) + fc["offset"],
                 f"plateau fit, R = {fc['R']:.3f} um")], "lag (s)", "MSD (um^2)")
    res.table("Tracks", list(tab.columns), tab.round(4).to_numpy())
    res.note("The moment scaling spectrum uses all moments of the displacement (not only the 2nd) and is more "
             "robust than an MSD exponent for classifying single tracks. Thresholds depend on track length and "
             "localisation error: calibrate them on simulations or on immobilised and free controls.")
    return res


register(Tool(
    id="diffusion_hmm", title="Diffusion-state HMM", area="Single-particle tracking", level="advanced",
    summary="Hidden Markov model of switching between diffusive states within tracks: D per state, switching rates "
            "and the state of every step.",
    help="""**What it does.** Finds how many diffusive states the molecules switch between (e.g. bound / free),
each state's D, how long molecules stay in each state, and labels every step with its most likely state.

**When to use it.** sptPALM of receptors or channels that transiently bind scaffolds; transcription factors binding
chromatin; any case where jump-distance analysis shows several populations and you want the kinetics.

**How it works.** Each 2-D step length r is emitted by hidden state k with a Rayleigh density
`p(r | k) = r / v_k exp(-r^2 / (2 v_k))`, `v_k = 2 D_k dt + 2 sigma^2`; states follow a Markov chain with per-frame
transition matrix P. Baum-Welch (expectation-maximisation with the scaled forward-backward algorithm) fits D and P on
all tracks jointly; Viterbi gives the state path; BIC chooses 1-3 states. vbSPT (Persson et al. 2013) is the
variational-Bayes version of this model.

**Pitfalls.** Steps are treated as independent given the state, but localisation error correlates consecutive steps;
this matters when sigma^2 is comparable to D dt. States with similar D or very short dwell times cannot be resolved.
BIC tends to add states with very large datasets.

**On the demo data.** 60 tracks of 150 frames switching between D = 0.05 and 0.8 um^2/s (P_12 = 0.05, P_21 = 0.1 per
frame): BIC picks 2 states, D and P are recovered and ~97 % of steps are assigned to the right state.""",
    input_kind="tracks", run=_run_hmm, demo=_demo_hmm, input_help=TRACKS_HELP,
    params=[DT,
            Param("sigma", "Localisation error", "float", 0.02, "Per-axis localisation error (um), subtracted from "
                  "the step variance.", 0, 1, 0.001, unit="um"),
            Param("n_states", "States", "choice", "auto", "Number of hidden states; auto = lowest BIC of 1-3.",
                  choices=["auto", "1", "2", "3"])],
    references=["Persson F., Linden M., Unoson C., Elf J. (2013) Extracting intracellular diffusive states and "
                "transition rates from single-molecule tracking data. Nat Methods 10:265-269.",
                "Rabiner L.R. (1989) A tutorial on hidden Markov models and selected applications in speech "
                "recognition. Proc IEEE 77:257-286.",
                "Das R., Cairo C.W., Coombs D. (2009) A hidden Markov model for single particle tracks quantifies "
                "dynamic interactions between LFA-1 and the actin cytoskeleton. PLoS Comput Biol 5:e1000556."],
    tags=["HMM", "states", "binding kinetics"],
))

register(Tool(
    id="motion_class", title="Motion classification and confinement", area="Single-particle tracking",
    level="advanced",
    summary="Classify each track as confined, free or directed by its moment scaling spectrum, and measure "
            "confinement radii.",
    help="""**What it does.** Labels every trajectory by its mode of motion and, for confined ones, estimates the
radius of the region the particle is trapped in (membrane corrals, clusters, synapses).

**When to use it.** Heterogeneous membrane protein mobility, cargo transport on microtubules, viruses entering cells.

**How it works.** Moment scaling spectrum (Ewers et al. 2005): for moments nu = 1..6 of the displacement,
`mu_nu(n) = < |r(t + n) - r(t)|^nu > ~ n^gamma_nu`; the slope S_MSS of gamma_nu versus nu is 0.5 for free diffusion,
lower for confinement and higher for directed motion. Tracks are classified with two thresholds. For confined tracks,
`MSD(t) = R^2 (1 - exp(-4 D t / R^2)) + c` is fitted; R^2 is the plateau for a reflecting disc of radius R.

**Pitfalls.** Short tracks give noisy S_MSS: classes overlap below ~50 points. Localisation error flattens short-lag
moments and makes free tracks look slightly confined. Thresholds are empirical; check them on simulations matching
your track length and noise.

**On the demo data.** 40 free (D = 0.3), 40 confined (R = 0.2 um) and 40 directed (v = 2 um/s) tracks of 100
points: the tool reports classification accuracy and the median fitted radius.""",
    input_kind="tracks", run=_run_motion, demo=_demo_motion, input_help=TRACKS_HELP,
    params=[DT,
            Param("low", "Confined below", "float", 0.3, "S_MSS below this = confined / sub-diffusive.", 0, 0.5,
                  0.01),
            Param("high", "Directed above", "float", 0.6, "S_MSS above this = directed.", 0.5, 1, 0.01),
            Param("min_length", "Min track length", "int", 30, "Shorter tracks are skipped (too noisy to classify).",
                  10, 10000, 1, unit="points")],
    references=["Ewers H. et al. (2005) Single-particle tracking of murine polyoma virus-like particles on live cells "
                "and artificial membranes. PNAS 102:15110-15115.",
                "Kusumi A., Sako Y., Yamamoto M. (1993) Confined lateral diffusion of membrane receptors as studied by "
                "single particle tracking (nanovid microscopy). Biophys J 65:2021-2040."],
    tags=["confinement", "MSS", "classification"],
))
