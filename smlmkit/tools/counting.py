"""Counting molecules: photobleaching step counting, binomial subunit analysis and DNA-PAINT qPAINT."""
from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd

from .. import core_bleach as cb
from .. import synth_count
from ..core_cluster import dbscan_clusters
from ..core_qpaint import dark_times, mean_dark_time, qpaint_groups
from ..registry import Param, Tool, register
from ..results import Result
from .common import hist_series, line, need_cols, unpack
from .postproc import LOCS_HELP

TRACES_HELP = ("CSV of intensity traces: one column per spot, one row per frame (background-subtracted or not). Long "
               "format with columns trace, frame, intensity is also accepted.")


@cache
def _traces(n=300, n_sub=4, p=0.7, seed=0):
    return synth_count.bleach_traces(n, n_sub, p, n_frames=500, bleach_frames=100, seed=seed)


def _demo_steps():
    tr, nd, _ = _traces()
    return {"traces": pd.DataFrame(tr.T), "n_true": nd}


def _as_array(tr):
    return np.asarray(tr.T if isinstance(tr, pd.DataFrame) else tr, float)


def _run_steps(data, penalty, min_len, quantise, use_filter):
    tr, t = unpack(data, "traces")
    arr = _as_array(tr)
    if arr.ndim != 2 or arr.shape[1] < 10:
        raise ValueError("need traces with at least 10 frames")
    res_list, unit = cb.analyse_traces(arr, penalty=penalty, min_len=min_len, use_filter=use_filter,
                                       quantise=quantise)
    key = "n_dyes" if quantise and unit else "n_down"
    counts = np.array([r[key] for r in res_list])
    ok = np.array([r["ok"] for r in res_list])
    res = Result(title="Photobleaching steps")
    res.metric("Traces", len(arr), help="Intensity traces analysed.")
    res.metric("Usable traces", 100 * float(ok.mean()), unit="%",
               help="Fraction with only downward steps (upward steps mean "
                    "blinking or another spot; those traces are excluded from the histogram).")
    if unit:
        res.metric("Unit step", unit, "a.u.", "Single-dye intensity: median size of the last step of each trace.")
    res.metric("Mean steps (usable)", float(counts[ok].mean()) if ok.any() else np.nan, help="Mean count per trace.")
    if "n_true" in t:
        nt = np.asarray(t["n_true"])
        res.metric("Exactly right", float((counts == nt).mean()), help="Fraction of traces whose count equals the "
                   "number of dyes that bleached during the simulated movie.")
    i = int(np.argmax([r["n_down"] for r in res_list]))
    x = np.arange(arr.shape[1])
    r0 = res_list[i]
    res.plot(f"Trace {i} with fitted steps", [line(x, arr[i], "raw", "var(--mute)"),
                                              line(x, r0["filtered"], "Chung-Kennedy filtered", "var(--accent3)"),
                                              line(x, r0["fit"], f"steps ({r0[key]})", "var(--accent2)", kind="step")],
             "frame", "intensity")
    j = int(np.argmin(np.abs(counts - 2) + 10 * ~ok))
    r1 = res_list[j]
    res.plot(f"Trace {j} with fitted steps", [line(x, arr[j], "raw", "var(--mute)"),
                                              line(x, r1["fit"], f"steps ({r1[key]})", "var(--accent2)", kind="step")],
             "frame", "intensity")
    h = np.bincount(counts[ok], minlength=9)
    series = [{"name": "found", "x": np.arange(len(h)), "y": h, "kind": "bar"}]
    if "n_true" in t:
        ht = np.bincount(np.asarray(t["n_true"]), minlength=len(h))[: len(h)]
        series.append({"name": "true", "x": np.arange(len(ht)), "y": ht, "kind": "bar"})
    res.plot("Step-count histogram", series, "bleaching steps per spot", "spots",
             caption="Feed this histogram to the binomial subunit fit.")
    sizes = np.concatenate([r["sizes"] for r in res_list if r["ok"]] or [np.zeros(0)])
    if len(sizes):
        s, _ = hist_series(sizes, 40, "step sizes")
        res.plot("Step sizes", [s], "intensity drop", "steps", caption="Peaks at 1, 2... unit steps; 2-unit steps are "
                 "two dyes bleaching together.")
    res.table("Per-trace counts", ["trace", "steps", "dyes", "upward steps", "usable"],
              [[k, r["n_down"], r["n_dyes"], r["n_up"], r["ok"]] for k, r in enumerate(res_list)])
    return res


def _demo_binom():
    tr, nd, _ = _traces()
    res_list, unit = cb.analyse_traces(tr)
    c = np.array([r["n_dyes"] for r in res_list if r["ok"]])
    return {"counts": pd.DataFrame({"steps": c}), "n": 4, "p": 0.7}


def _run_binom(data, n_max, zero_truncated, robust):
    tab, t = unpack(data, "counts")
    names = ("dyes", "n_dyes", "steps", "n_steps", "count", "counts")  # quantised dye counts preferred
    col = sorted([c for c in tab.columns if str(c).lower() in names], key=lambda c: names.index(str(c).lower()))
    if not col:
        raise ValueError("need a column named steps (one step count per spot)")
    counts = pd.to_numeric(tab[col[0]], errors="coerce").dropna().astype(int).to_numpy()
    fit = cb.fit_binomial(counts, n_max, zero_truncated, robust)
    res = Result(title="Binomial subunit analysis")
    res.metric("Subunits n", fit["n"], help="Number of labelled sites per complex with the highest likelihood.")
    res.metric("Labelling probability p", fit["p"], help="Probability each site carries a fluorescent dye "
               "(labelling x maturation x not pre-bleached).")
    res.metric("p 95 % CI", f"{fit['p_ci'][0]:.3f}-{fit['p_ci'][1]:.3f}", help="Profile-likelihood interval for p at "
               "the best n.")
    if robust:
        res.metric("Miscounted fraction", fit["eps"], help="Fraction of spots the model attributes to counting "
                   "errors (spread over all counts).")
    res.metric("Spots", fit["n_traces"], help="Step counts used (zeros excluded when zero-truncated).")
    if "n" in t:
        res.metric("Simulated n, p", f"{t['n']}, {t['p']}", help="Ground truth of the demo.")
    best = next(r for r in fit["rows"] if r["n"] == fit["n"])
    ks = best["ks"]
    series = [{"name": "observed", "x": ks, "y": fit["hist"][ks], "kind": "bar"},
              {"name": f"n = {fit['n']}, p = {fit['p']:.2f}", "x": ks, "y": best["expected"], "kind": "scatter"}]
    alt = [r for r in fit["rows"] if r["n"] in (fit["n"] - 1, fit["n"] + 1)]
    for r in alt:
        series.append(line(ks, r["expected"], f"n = {r['n']} (p = {r['p']:.2f})", dash=True))
    res.plot("Observed vs binomial model", series, "steps per spot", "spots")
    ll = np.array([r["loglik"] for r in fit["rows"]])
    res.plot("Log-likelihood by subunit number", [{"name": "log L", "x": [r["n"] for r in fit["rows"]],
                                                  "y": ll - ll.max(), "kind": "bar"}], "n", "log L - max",
             caption="Differences of > 2 log-units are strong evidence; < 1 means the data cannot tell them apart.")
    res.table("Fit for each n", ["n", "p", "eps", "log L", "chi2", "df", "p-value"],
              [[r["n"], r["p"], r["eps"], r["loglik"], r["chi2"], r["df"], r["pvalue"]] for r in fit["rows"]])
    second = sorted(ll)[-2] if len(ll) > 1 else -np.inf
    res.note(f"Best n = {fit['n']} beats the next best by {ll.max() - second:.1f} log-likelihood units. Always "
             "check with a known standard (e.g. a monomer and a tandem dimer of the same label): p is a property of "
             "the label and the imaging, and n and p trade off when p is low.")
    return res


def _demo_qpaint():
    locs, truth = synth_count.paint_clusters(n_frames=40000, seed=1)
    return {"locs": locs, "truth": truth}


def _run_qpaint(data, eps, min_samples, tau_1, gap, min_events, estimator):
    df, t = unpack(data, "locs")
    need_cols(df, ["frame", "x", "y"], "localisation table")
    lab, _ = dbscan_clusters(df[["x", "y"]].to_numpy(), eps, min_samples)
    g = qpaint_groups(df, lab, tau_1, gap, min_events, estimator)
    if len(g) == 0:
        raise ValueError("no groups found: increase eps or lower min_samples")
    rel = g[g["reliable"]]
    res = Result(title="qPAINT counting")
    res.metric("Groups", len(g), help="DBSCAN groups of localisations (binding sites close together).")
    res.metric("Reliable groups", len(rel), help=f"Groups with >= {min_events} binding events.")
    res.metric("Median sites / group", float(rel["n_est"].median()) if len(rel) else np.nan,
               help="n = tau_1 / tau_d for each group.")
    if "truth" in t:
        tr = t["truth"]
        maj = df.groupby(lab)["group"].agg(lambda v: v.mode()[0])
        g["true"] = [int(tr["n_sites"].iloc[maj[k]]) for k in g["group"]]
        rel = g[g["reliable"]]
        res.metric("Rounded n correct", float((np.round(rel["n_est"]) == rel["true"]).mean()),
                   help="Fraction of reliable groups whose rounded estimate equals the simulated site number.")
        res.metric("Mean relative error", float(np.mean(np.abs(rel["n_est"] - rel["true"]) / rel["true"])),
                   help="|estimate - true| / true, averaged.")
        res.plot("Estimated vs true sites", [
            {"name": "groups", "x": rel["true"] + np.random.default_rng(0).uniform(-.15, .15, len(rel)),
             "y": rel["n_est"], "kind": "scatter"},
            line([0.5, rel["true"].max() + 0.5], [0.5, rel["true"].max() + 0.5], "y = x", dash=True)],
            "true docking sites", "qPAINT estimate")
    s, _ = hist_series(rel["n_est"], np.arange(0.25, rel["n_est"].max() + 0.75, 0.25), "groups")
    res.plot("Distribution of estimates", [s], "estimated sites (tau_1 / tau_d)", "groups",
             caption="Peaks near integers show that counting works; their width comes from the random number of "
             "binding events observed.")
    k = int(rel.sort_values("n_locs").index[len(rel) // 2]) if len(rel) else 0
    sub = df[lab == g.loc[k, "group"]]
    dt = np.sort(dark_times(sub["frame"], gap))
    if len(dt) > 1:
        tau = mean_dark_time(dt, estimator)
        res.plot(f"Dark times of group {int(g.loc[k, 'group'])}", [
            line(dt, np.arange(1, len(dt) + 1) / len(dt), "empirical CDF", kind="step"),
            line(dt, 1 - np.exp(-dt / tau), f"1 - exp(-t / {tau:.0f})", dash=True)], "dark time (frames)", "CDF")
    cols = ["group", "n_locs", "n_events", "tau_d", "n_est", "x", "y", "reliable"] + (["true"] if "true" in g else [])
    res.table("Groups", cols, g[cols].round(3).to_numpy())
    res.note(f"tau_1 = {tau_1:g} frames is the single-site mean dark time; measure it on a sample with one docking "
             "site per structure, at the same imager concentration. The estimate's relative error is about "
             "1 / sqrt(number of dark times), so long acquisitions (many binding events) are essential.")
    return res


register(Tool(
    id="bleach_steps", title="Photobleaching step counting", area="Counting", level="routine",
    summary="Count bleaching steps in single-spot intensity traces (Chung-Kennedy filter + Kalafut-Visscher steps).",
    help="""**What it does.** Counts how many fluorophores were in each diffraction-limited spot from the staircase
of its intensity as the dyes bleach one by one: the first step towards the subunit stoichiometry of ion channels and
receptors.

**When to use it.** Subunit counting of membrane proteins tagged with GFP or dyes, imaged by TIRF until bleached.

**How it works.** (1) Step finding (Kalafut & Visscher 2008): starting from one level, the change point that most
reduces the residual sum of squares is added while the Schwarz information criterion
`SIC = penalty (k + 2) ln n + n ln(SSE / n)` decreases. (2) The Chung-Kennedy filter (forward/backward running means
weighted by their recent prediction errors) gives an edge-preserving smoothed trace for display, and can optionally
guide where steps are placed. (3) A unit step (one dye) is estimated as the median size of each trace's LAST step;
steps smaller than half a unit are pruned, and each step counts as round(size / unit) dyes, so two dyes bleaching
in the same frame count as two. Traces with upward steps are flagged unusable.

**Pitfalls.** The published SIC (penalty 1) over-fits on our simulated traces (42 % over-counted); penalty 2 is the
default. Dyes bleached before acquisition start, or in the first frames, are missed. Spots containing two complexes
or blinking dyes corrupt counts: use low expression and check traces by eye.

**On the demo data.** 300 simulated tetramers, labelling probability 0.7, 500 frames, step height 100, noise SD 20.
With the default settings about 98 % of traces are counted exactly (89 % without the unit-step refinement).""",
    input_kind="traces", run=_run_steps, demo=_demo_steps, input_help=TRACES_HELP,
    params=[Param("penalty", "SIC penalty", "float", 2.0, "Multiplies the complexity term of the information "
                  "criterion. Higher = fewer, surer steps; 1 = the published criterion.", 0.5, 10, 0.1),
            Param("min_len", "Min plateau", "int", 3, "Shortest plateau between steps, in frames.", 1, 50, 1,
                  unit="frames"),
            Param("quantise", "Unit-step refinement", "bool", True, "Estimate the single-dye step, prune smaller "
                  "steps and count double-size steps as two dyes."),
            Param("use_filter", "Filter-guided placement", "bool", False, "Use the Chung-Kennedy filtered trace to "
                  "choose step positions (the information criterion is still evaluated on raw data).")],
    references=["Ulbrich M.H., Isacoff E.Y. (2007) Subunit counting in membrane-bound proteins. Nat Methods 4:319-321.",
                "Kalafut B., Visscher K. (2008) An objective, model-independent method for detection of non-uniform "
                "steps in noisy signals. Comput Phys Commun 179:716-723.",
                "Chung S.H., Kennedy R.A. (1991) Forward-backward non-linear filtering technique for extracting small "
                "biological signals from noise. J Neurosci Methods 40:71-86."],
    tags=["photobleaching", "stoichiometry", "step finding"],
))

register(Tool(
    id="subunit_count", title="Binomial subunit analysis", area="Counting", level="routine",
    summary="Fit step-count histograms with a zero-truncated binomial to estimate subunit number and labelling "
            "probability.",
    help="""**What it does.** Turns a histogram of bleaching steps per spot into the number of subunits n and the
probability p that each subunit is fluorescent, with confidence limits and a comparison of neighbouring n.

**When to use it.** After step counting, to infer stoichiometry (e.g. a tetrameric channel with p ~ 0.7 shows many
spots with 2 or 3 steps).

**How it works.** If each of n sites is fluorescent with probability p, the number of dyes per complex is
Binomial(n, p). Complexes with no dye are invisible, so the model is zero-truncated:
`P(k | k > 0) = C(n,k) p^k (1-p)^(n-k) / (1 - (1-p)^n)`. For every n, p is found by maximum likelihood; the n with the
highest likelihood wins (all n have the same number of parameters). The robust option adds a fraction eps of
miscounted spots spread over all counts, so one spurious 5-step trace cannot force n = 5. The 95 % interval for p is
from the profile likelihood.

**Pitfalls.** n and p are confounded when p is low (the binomial approaches a Poisson): in our tests n = 4 with
p = 0.3 was fitted as n = 8, p = 0.14. Validate p with a known standard. Missed steps (simultaneous bleaching,
pre-bleached dyes) lower the apparent p; aggregation raises the apparent n.

**On the demo data.** Step counts from the bleach_steps demo (300 tetramers, p = 0.7): the fit returns n = 4 and
p = 0.674 (95 % CI 0.650-0.700). p comes out slightly low because dyes that bleach in the first frames are missed.""",
    input_kind="table", run=_run_binom, demo=_demo_binom,
    input_help="CSV with a column 'dyes' or 'steps': one count per spot (e.g. the bleach_steps per-trace table; its "
               "quantised 'dyes' column is used when present).",
    params=[Param("n_max", "Largest n tested", "int", 8, "Subunit numbers 1..n_max are compared.", 2, 20, 1),
            Param("zero_truncated", "Zero-truncated", "bool", True, "Spots with no fluorescent subunit cannot be "
                  "seen; keep on unless zeros were genuinely counted."),
            Param("robust", "Allow miscounts", "bool", True, "Fit a small fraction of miscounted spots so outliers do "
                  "not dictate n.")],
    references=["Ulbrich M.H., Isacoff E.Y. (2007) Subunit counting in membrane-bound proteins. Nat Methods 4:319-321.",
                "McGuire H., Aurousseau M.R.P., Bowie D., Blunck R. (2012) Automating single subunit counting of "
                "membrane proteins in mammalian cells. J Biol Chem 287:35912-35921."],
    tags=["stoichiometry", "binomial", "subunits"],
))

register(Tool(
    id="qpaint", title="qPAINT site counting", area="Counting", level="advanced",
    summary="Count DNA-PAINT docking sites in each nanostructure from the dark times between imager binding events.",
    help="""**What it does.** Counts how many binding sites (hence target molecules) are in a structure too small to
resolve them individually, using binding kinetics instead of resolution (Jungmann et al. 2016).

**When to use it.** DNA-PAINT data where you want copy numbers per cluster (receptors per synapse, proteins per
complex), or to check DNA-origami incorporation.

**How it works.** Localisations are grouped with DBSCAN. Within a group, consecutive frames with localisations (gaps
up to `gap` frames) form binding events; the dark times between events are collected and their mean tau_d is
estimated by maximum likelihood (the sample mean, efficient for exponential dark times) or, as in the original paper,
by fitting the empirical CDF with `1 - exp(-t / tau_d)` (about 6 % low and noisier in our tests with 30 dark times).
Each site is visited at rate k_on c, so n sites give
`tau_d = 1 / (n k_on c)` and `n = tau_1 / tau_d`, with tau_1 the single-site dark time from a calibration sample.

**Pitfalls.** The precision is limited by the number of binding events (~1/sqrt(events)); bleaching of docking sites,
drift that splits groups, and imager concentration changes between calibration and sample all bias n. Groups that
merge two structures count both.

**On the demo data.** 72 groups with 1-6 sites (12 each), 40 000 frames, single-site dark time 2000 frames: 83 % of
groups are exactly right after rounding (mean relative error 12 %; 72 % and 15 % with the CDF-fit estimator).""",
    input_kind="locs", run=_run_qpaint, demo=_demo_qpaint, input_help=LOCS_HELP,
    params=[Param("eps", "Grouping radius", "float", 40.0, "DBSCAN eps to group localisations of one structure.",
                  1, 500, 1, unit="nm"),
            Param("min_samples", "Min localisations", "int", 5, "DBSCAN min_samples.", 2, 200, 1),
            Param("tau_1", "Single-site dark time", "float", 2000.0, "Mean dark time of a single docking site, "
                  "measured on a calibration sample (frames).", 1, 1e7, 1, unit="frames"),
            Param("gap", "Gap tolerance", "int", 1, "Dark frames allowed inside one binding event.", 0, 20, 1,
                  unit="frames"),
            Param("min_events", "Min events", "int", 4, "Groups with fewer binding events are flagged unreliable.",
                  1, 100, 1),
            Param("estimator", "Dark-time estimator", "choice", "mle", "mle = mean of the dark times (maximum "
                  "likelihood); cdf = least-squares fit of the cumulative distribution (original qPAINT recipe).",
                  choices=["mle", "cdf"])],
    references=["Jungmann R., Avendano M.S., Dai M., Woehrstein J.B., Agasti S.S., Feiger Z., Rodal A., Yin P. (2016) "
                "Quantitative super-resolution imaging with qPAINT. Nat Methods 13:439-442.",
                "Schnitzbauer J., Strauss M.T., Schlichthaerle T., Schueder F., Jungmann R. (2017) Super-resolution "
                "microscopy with DNA-PAINT. Nat Protoc 12:1198-1228."],
    tags=["DNA-PAINT", "qPAINT", "counting"],
))
