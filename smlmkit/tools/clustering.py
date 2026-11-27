"""Nanoscale organisation: DBSCAN clusters, Ripley's K/L/H functions and the pair-correlation function."""
from __future__ import annotations

from functools import cache

import numpy as np
import pandas as pd

from .. import synth_smlm
from ..core_cluster import (bounding_box, csr_envelope, dbscan_clusters, fit_pc_measured, fit_pc_model,
                            pair_correlation, ripley)
from ..registry import Param, Tool, register
from ..results import Result
from .common import hist_series, line, locs_image, need_cols, to_px, unpack
from .postproc import LOCS_HELP

TRUE = {"n_clusters": 30, "sigma_c": 40.0, "per_cluster": 15, "n_background": 300, "fov": 6400.0}


@cache
def _cluster_data(blinking=True, seed=5):
    em, lab = synth_smlm.clusters(TRUE["n_clusters"], TRUE["sigma_c"], TRUE["per_cluster"], TRUE["n_background"],
                                  TRUE["fov"], seed=seed)
    if blinking:
        df = synth_smlm.simulate_locs(em, n_frames=3000, p_on=0.0015, p_off=0.6, p_bleach=0.15, photons=1500,
                                      seed=seed)
    else:  # one localisation per molecule (perfect blink merging)
        rng = np.random.default_rng(seed)
        df = pd.DataFrame({"frame": 0, "x": em[:, 0] + rng.normal(0, 8, len(em)),
                           "y": em[:, 1] + rng.normal(0, 8, len(em)), "precision": 8.0, "emitter": np.arange(len(em))})
    df["cluster_true"] = lab[df["emitter"].to_numpy()]
    return df, em, lab


def _demo_dbscan():
    df, em, lab = _cluster_data()
    centres = np.array([em[lab == k].mean(axis=0) for k in range(TRUE["n_clusters"])])
    return {"locs": df, "true_centres": centres}


def _run_dbscan(data, eps, min_samples):
    df, t = unpack(data, "locs")
    need_cols(df, ["x", "y"], "localisation table")
    xy = df[["x", "y"]].to_numpy()
    lab, tab = dbscan_clusters(xy, eps, min_samples)
    res = Result(title="DBSCAN clusters")
    res.metric("Clusters", len(tab), help="Groups of >= min_samples points connected through eps-neighbourhoods.")
    res.metric("Points in clusters", float((lab >= 0).mean()), help="Fraction of localisations assigned to a cluster.")
    if len(tab):
        res.metric("Median radius of gyration", float(tab["rg"].median()), "nm", "RMS distance of a cluster's "
                   "localisations from its centre.")
        res.metric("Median localisations / cluster", float(tab["n"].median()), help="Includes repeated blinks.")
    if "cluster_true" in df:
        from sklearn.metrics import adjusted_rand_score
        res.metric("Adjusted Rand index", adjusted_rand_score(df["cluster_true"], lab), help="Agreement of the "
                   "clustering with the simulated cluster membership (1 = identical, 0 = chance).")
    if "true_centres" in t and len(tab):
        from scipy.spatial import cKDTree
        d, _ = cKDTree(tab[["x", "y"]].to_numpy()).query(t["true_centres"])
        res.metric("True clusters recovered", float((d < 100).mean()), help="Fraction of simulated clusters with a "
                   "found cluster centre within 100 nm.")
    box = bounding_box(xy)
    img, px, box = locs_image(df, px=max(12.5, (box[2] - box[0]) / 512), box=box)
    ov = []
    if len(tab):
        cx, cy = to_px(tab, px, box)
        ov.append({"x": cx, "y": cy, "color": "#3dff8f", "r": 6})
    if "true_centres" in t:
        tc = pd.DataFrame(t["true_centres"], columns=["x", "y"])
        tx, ty = to_px(tc, px, box)
        ov.append({"x": tx, "y": ty, "color": "#ff3fa4", "r": 2})
    res.image("Localisations and clusters", img, "Green circles: DBSCAN clusters; small magenta: true centres "
              "(demo).", cmap="fire", overlay=ov)
    if len(tab):
        s, _ = hist_series(tab["rg"], 30, "clusters")
        res.plot("Cluster size", [s], "radius of gyration (nm)", "clusters")
        s2, _ = hist_series(tab["n"], 30, "clusters")
        res.plot("Localisations per cluster", [s2], "localisations", "clusters")
        res.table("Clusters", ["id", "n", "x", "y", "rg", "area", "density"], tab.round(3).to_numpy())
    res.note("DBSCAN finds clusters of any shape and labels sparse points as noise, but the answer depends on eps "
             "and min_samples: choose eps near the expected cluster radius and min_samples above the number of "
             "localisations one molecule gives by repeated blinking, otherwise single molecules become 'clusters'.")
    return res


def thomas_H(r, labels, sigma, area):
    """Expected H(r) for Gaussian clusters of SD sigma placed at random, given the realised cluster sizes n_k
    (labels, -1 = background): K(r) = pi r^2 + A sum_k n_k (n_k - 1) / (n (n - 1)) (1 - exp(-r^2 / (4 sigma^2)))."""
    labels = np.asarray(labels)
    nk = np.bincount(labels[labels >= 0])
    n = len(labels)
    k = np.pi * r ** 2 + area * (nk * (nk - 1)).sum() / (n * (n - 1)) * (1 - np.exp(-r ** 2 / (4 * sigma ** 2)))
    return np.sqrt(k / np.pi) - r


def _demo_ripley():
    # cluster centres uniform over the whole window (no margin), points outside the window dropped, so the
    # pattern is a stationary Thomas process seen through the window, as the theory assumes
    em, lab = synth_smlm.clusters(TRUE["n_clusters"], TRUE["sigma_c"], TRUE["per_cluster"], TRUE["n_background"],
                                  TRUE["fov"], seed=1, margin=0.0)
    rng = np.random.default_rng(1)
    xy = em + rng.normal(0, 8, em.shape)
    keep = (xy >= 0).all(axis=1) & (xy <= TRUE["fov"]).all(axis=1)
    df = pd.DataFrame({"frame": 0, "x": xy[keep, 0], "y": xy[keep, 1], "precision": 8.0})
    return {"locs": df, "lab": lab[keep]}


def _run_ripley(data, r_max, n_steps, n_sim, correction):
    df, t = unpack(data, "locs")
    need_cols(df, ["x", "y"], "localisation table")
    xy = df[["x", "y"]].to_numpy()
    box = bounding_box(xy)
    if "lab" in t:
        box = (0.0, 0.0, TRUE["fov"], TRUE["fov"])
    r = np.linspace(r_max / n_steps, r_max, n_steps)
    K, L, H = ripley(xy, r, box, correction)
    lo, hi, mid = csr_envelope(len(xy), box, r, n_sim, correction)
    res = Result(title="Ripley's K, L and H")
    j = int(np.argmax(H))
    res.metric("Max H(r)", float(H[j]), "nm", "Peak of L(r) - r: how much more clustered than random.")
    res.metric("r at max H", float(r[j]), "nm", "Distance of strongest clustering; for Gaussian clusters it grows "
               "with cluster size (not equal to the radius).")
    above = H > hi
    res.metric("Radii above CSR envelope", float(above.mean()), help="Fraction of tested radii where H(r) exceeds the "
               "97.5 % quantile of complete spatial randomness.")
    series = [line(r, H, "H(r) data", "var(--accent)"), line(r, hi, "CSR 97.5 %", "var(--mute)", dash=True),
              line(r, lo, "CSR 2.5 %", "var(--mute)", dash=True)]
    if "lab" in t:
        A = (box[2] - box[0]) * (box[3] - box[1])
        # localisation error (8 nm) widens clusters: sigma_eff^2 = sigma_c^2 + 8^2
        th = thomas_H(r, t["lab"], np.hypot(TRUE["sigma_c"], 8.0), A)
        series.append(line(r, th, "analytic (Thomas process)", "var(--accent2)"))
        res.metric("Max |data - analytic|", float(np.max(np.abs(H - th))), "nm", "Largest deviation of the measured "
                   "H(r) from the theoretical curve of the simulated process.")
    res.plot("H(r) = L(r) - r", series, "r (nm)", "H(r) (nm)",
             caption="Above the envelope: clustering at that scale. Below: dispersion (regular spacing).")
    res.plot("K(r)", [line(r, K / 1e6, "K(r) data"), line(r, np.pi * r ** 2 / 1e6, "pi r^2 (random)", dash=True)],
             "r (nm)", "K(r) (um^2)")
    res.table("Ripley functions", ["r (nm)", "K (nm^2)", "L (nm)", "H (nm)", "CSR low", "CSR high"],
              np.column_stack([r, K, L, H, lo, hi]).round(3))
    res.note("K(r) is the expected number of other points within r of a point, divided by density. Translation edge "
             "correction weights each pair by the area of the window shifted by their separation, so points near "
             "the border are not under-counted. Always analyse a region fully inside the cell: empty space outside "
             "the cell looks like clustering.")
    return res


def _demo_pc():
    df, em, lab = _cluster_data()
    n = df.groupby("emitter").size().to_numpy()
    return {"locs": df, "m_true": float((n * (n - 1)).sum() / n.sum())}


def _run_pc(data, r_max, dr, blink_model):
    df, t = unpack(data, "locs")
    need_cols(df, ["x", "y"], "localisation table")
    xy = df[["x", "y"]].to_numpy()
    box = bounding_box(xy)
    edges = np.arange(0, r_max + dr, dr)
    r, g = pair_correlation(xy, edges, box)
    dens = len(xy) / ((box[2] - box[0]) * (box[3] - box[1]))
    use_prec = blink_model == "precisions" and "precision" in df
    fit = fit_pc_measured(r, g, dens, df["precision"]) if use_prec else fit_pc_model(r, g, dens)
    res = Result(title="Pair-correlation analysis")
    res.metric("Repeat appearances m", fit["m_repeats"], help="Mean number of OTHER localisations of the same "
               "molecule per localisation, from the blinking term: m = A_s 4 pi sigma^2 density.")
    if "m_true" in t:
        res.metric("m (simulated truth)", t["m_true"], help="Computed directly from the simulated molecule identities.")
    res.metric("Blinking term width sigma", fit["sigma"], "nm", "Fitted width of the self-correlation peak, or (with "
               "the precisions model) the RMS of the measured precisions.")
    res.metric("Clustering amplitude A_p", fit["A_p"], help="Excess density of OTHER molecules near a molecule, at "
               "r = 0. 0 = no protein clustering beyond blinking.")
    res.metric("Correlation length xi", fit["xi"], "nm", "Decay length of the clustering term (phenomenological "
               "cluster size).")
    sig_ = fit["sigma"]
    res.plot("g(r) and model", [
        {"name": "g(r) data", "x": r, "y": g, "kind": "scatter"},
        line(fit["r"], fit["fit"], "fit", "var(--accent2)"),
        line(fit["r"], fit["self"] if "self" in fit else 1 + fit["A_s"] * np.exp(-fit["r"] ** 2 / (4 * sig_ ** 2)),
             "blinking term", "var(--accent3)", dash=True),
        line(r, 1 + fit["A_p"] * np.exp(-r / fit["xi"]), "clustering term", "var(--accent)", dash=True)],
        "r (nm)", "g(r)", caption="g = 1 for a random arrangement. The narrow peak is the same molecules seen "
        "repeatedly; the broad tail is genuine clustering.")
    res.table("g(r)", ["r (nm)", "g"], np.column_stack([r, g]).round(4))
    res.note("Model (after Sengupta et al. 2011): g(r) = 1 + blinking term + A_p exp(-r / xi). With the "
             "'precisions' model the blinking term's shape is built from the measured precisions (pairs of "
             "localisations of one molecule are separated by a Gaussian of variance p_i^2 + p_j^2 per axis), so only "
             "its amplitude m is fitted; 'gaussian' fits A_s exp(-r^2 / 4 sigma^2) with free sigma. The clustering "
             "term is not convolved with the PSF, a good approximation when xi >> sigma. Fitting the blinking term "
             "separately avoids reporting overcounting as clustering.")
    return res


register(Tool(
    id="dbscan", title="DBSCAN cluster analysis", area="Clustering", level="routine",
    summary="Group localisations into nanoclusters by density and measure their size, shape and content.",
    help="""**What it does.** Finds dense groups of localisations (protein nanoclusters, receptor islands) and reports
each cluster's number of localisations, centre, radius of gyration, convex-hull area and density.

**When to use it.** Quantifying clustering of membrane proteins, synaptic nanodomains, or grouping DNA-PAINT
localisations by binding site before counting.

**How it works.** DBSCAN (Ester et al. 1996): a point with >= `min_samples` neighbours within `eps` is a core point;
clusters are core points connected through overlapping neighbourhoods plus their border points; everything else is
noise. Cluster statistics are computed from member coordinates.

**Pitfalls.** Results depend strongly on eps and min_samples; report them. Blinking makes one molecule look like a
small cluster: merge blinks first or set min_samples above the typical number of repeats. Varying density across the
cell breaks a single eps.

**On the demo data.** 30 Gaussian clusters (SD 40 nm, ~15 molecules each) plus 300 scattered molecules, every
molecule blinking several times; truth labels let the tool compute the adjusted Rand index and cluster recovery.""",
    input_kind="locs", run=_run_dbscan, demo=_demo_dbscan, input_help=LOCS_HELP,
    params=[Param("eps", "Neighbourhood radius (eps)", "float", 50.0, "Two points closer than eps are neighbours. "
                  "About the cluster radius or less.", 1, 1000, 1, unit="nm"),
            Param("min_samples", "Min points", "int", 12, "Neighbours (including itself) a point needs to be a core "
                  "point. Raise it above the blinks per molecule.", 2, 500, 1)],
    references=["Ester M., Kriegel H.-P., Sander J., Xu X. (1996) A density-based algorithm for discovering clusters "
                "in large spatial databases with noise. Proc KDD-96, 226-231.",
                "Endesfelder U. et al. (2011) Chemically induced photoswitching of fluorescent probes - a general "
                "concept for super-resolution microscopy. Molecules 16:3106-3118."],
    tags=["clustering", "DBSCAN", "nanoclusters"],
))

register(Tool(
    id="ripley", title="Ripley's K / L / H functions", area="Clustering", level="routine",
    summary="Test whether points are clustered, random or dispersed at each distance, against a random envelope.",
    help="""**What it does.** Summarises spatial organisation over a range of distances without choosing clusters:
H(r) > 0 means more neighbours within r than a random arrangement, H(r) < 0 fewer.

**When to use it.** First look at whether a protein is clustered and at what scale; comparing conditions.

**How it works.** `K(r) = A / (n (n - 1)) sum_{i != j} w_ij 1(d_ij <= r)` with translation edge correction
`w_ij = A / ((W - |dx|)(H - |dy|))`; `L(r) = sqrt(K / pi)`, `H(r) = L(r) - r`. Complete spatial randomness gives
K = pi r^2 and H = 0; the 2.5-97.5 % envelope comes from `n_sim` simulations of random points in the same window.

**Pitfalls.** The window must be the region where molecules can be (crop to the cell). Multiple blinks of one molecule
create apparent clustering at the precision scale: merge first or read r below ~3 x precision with caution. The r of
maximum H is not the cluster radius. The pointwise envelope is not a formal test over all r at once.

**On the demo data.** One localisation per molecule (8 nm error) of the clustered pattern; the measured H(r) is
plotted with the expected curve for the simulated Gaussian clusters (given their realised sizes), which it should
follow closely. The remaining difference is chance placement of only 30 clusters in a finite window: over four
random seeds the largest deviation was 5-18 nm for a peak H of ~270 nm.""",
    input_kind="locs", run=_run_ripley, demo=_demo_ripley, input_help=LOCS_HELP,
    params=[Param("r_max", "Max radius", "float", 300.0, "Largest distance analysed (well below the window size).",
                  10, 5000, 10, unit="nm"),
            Param("n_steps", "Radii", "int", 30, "Number of radii between r_max / n_steps and r_max.", 5, 200, 1),
            Param("n_sim", "CSR simulations", "int", 39, "Random patterns for the envelope (39 gives the 2.5-97.5 % "
                  "range coarsely; 99+ is smoother but slower).", 5, 999, 1),
            Param("correction", "Edge correction", "choice", "translation", "translation = weight pairs by the "
                  "overlap of the shifted window; none = no correction (biased near borders).",
                  choices=["translation", "none"])],
    references=["Ripley B.D. (1977) Modelling spatial patterns. J R Stat Soc B 39:172-212.",
                "Ohser J. (1983) On estimators for the reduced second moment measure of point processes. Math "
                "Operationsforsch Stat Ser Stat 14:63-71.",
                "Owen D.M. et al. (2010) PALM imaging and cluster analysis of protein heterogeneity at the cell "
                "surface. J Biophotonics 3:446-454."],
    tags=["Ripley", "spatial statistics"],
))

register(Tool(
    id="pair_correlation", title="Pair correlation with blinking correction", area="Clustering", level="advanced",
    summary="g(r) of localisations, separating repeated blinking of single molecules from real protein clustering.",
    help="""**What it does.** Computes the pair-correlation function g(r) (density of neighbours at distance r relative
to random) and fits it with two terms: the self-clustering created by one molecule appearing many times, and genuine
clustering of different molecules (Sengupta et al. 2011).

**When to use it.** PALM / STORM of membrane proteins, where photoblinking alone can make a random distribution look
clustered; estimating overcounting.

**How it works.** g(r) uses ring histograms of pair distances with translation edge correction. The fit is
`g(r) = 1 + A_s exp(-r^2 / 4 sigma^2) + A_p exp(-r / xi)`. Two localisations of the same molecule are separated by
the difference of two Gaussian errors (variance 2 sigma^2 per axis), which gives the first term; its amplitude gives
the mean number of extra appearances per localisation, `m = A_s 4 pi sigma^2 rho`. Because precisions vary from
localisation to localisation, the default model builds this term's shape from the measured precision column (a
mixture of Gaussians) and fits only m.

**Pitfalls.** The clustering term here is not convolved with the PSF (simpler, fine when xi >> sigma). If clusters are
as small as the precision, the two terms cannot be separated. Crop to a region inside the cell.

**On the demo data.** The blinking cluster dataset: the estimated m is compared with the value computed from the
simulated molecule identities.""",
    input_kind="locs", run=_run_pc, demo=_demo_pc, input_help=LOCS_HELP,
    params=[Param("r_max", "Max radius", "float", 400.0, "Largest distance analysed.", 20, 3000, 10, unit="nm"),
            Param("dr", "Ring width", "float", 5.0, "Width of each distance ring; about half the precision.", 1, 100,
                  1, unit="nm"),
            Param("blink_model", "Blinking term", "choice", "precisions", "precisions = shape from the precision "
                  "column (only the amplitude is fitted; recommended); gaussian = single Gaussian with fitted width.",
                  choices=["precisions", "gaussian"])],
    references=["Sengupta P., Jovanovic-Talisman T., Skoko D., Renz M., Veatch S.L., Lippincott-Schwartz J. (2011) "
                "Probing protein heterogeneity in the plasma membrane using PALM and pair correlation analysis. Nat "
                "Methods 8:969-975.",
                "Veatch S.L. et al. (2012) Correlation functions quantify super-resolution images and estimate "
                "apparent clustering due to over-counting. PLoS One 7:e31457."],
    tags=["pair correlation", "blinking", "overcounting"],
))
