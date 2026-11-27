"""Spatial organisation of localisations: DBSCAN clusters, Ripley's K/L/H and the pair-correlation function.

- `dbscan_clusters(xy, eps, min_samples)`   labels (-1 = noise) and a per-cluster statistics table
- `ripley(xy, radii, box, correction)`      K(r), L(r), H(r) with translation edge correction (Ohser 1983)
- `csr_envelope(n, box, radii, n_sim)`      pointwise 2.5-97.5 % envelope of H(r) under complete spatial randomness
- `pair_correlation(xy, radii, box)`        g(r) with the same edge correction
- `fit_pc_model(r, g, density, sigma)`      g(r) = 1 + A_s exp(-r^2/4 s^2) + A_p exp(-r/xi): blinking (stochastic
                                            self-clustering, Sengupta et al. 2011) + molecular clustering terms
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.spatial import ConvexHull, cKDTree


def dbscan_clusters(xy: np.ndarray, eps: float = 50.0, min_samples: int = 8):
    """Run DBSCAN (Ester et al. 1996). Returns (labels, table with id, n, x, y, rg (nm), area (nm^2), density)."""
    from sklearn.cluster import DBSCAN
    xy = np.asarray(xy, float).reshape(-1, 2)
    if len(xy) == 0:
        return np.zeros(0, int), pd.DataFrame(columns=["id", "n", "x", "y", "rg", "area", "density"])
    lab = DBSCAN(eps=eps, min_samples=min_samples).fit(xy).labels_
    rows = []
    for k in np.unique(lab[lab >= 0]):
        p = xy[lab == k]
        c = p.mean(axis=0)
        rg = float(np.sqrt(((p - c) ** 2).sum(axis=1).mean()))
        try:
            area = float(ConvexHull(p).volume) if len(p) >= 3 else 0.0
        except Exception:  # collinear points
            area = 0.0
        rows.append((int(k), len(p), c[0], c[1], rg, area, len(p) / area if area > 0 else np.nan))
    return lab, pd.DataFrame(rows, columns=["id", "n", "x", "y", "rg", "area", "density"])


def bounding_box(xy):
    xy = np.asarray(xy, float)
    return float(xy[:, 0].min()), float(xy[:, 1].min()), float(xy[:, 0].max()), float(xy[:, 1].max())


def _weighted_pairs(xy, rmax, box, correction):
    """Distances of unordered pairs within rmax and their edge-correction weights (1 / overlap area)."""
    x0, y0, x1, y1 = box
    W, H = x1 - x0, y1 - y0
    pairs = cKDTree(xy).query_pairs(rmax, output_type="ndarray")
    if len(pairs) == 0:
        return np.zeros(0), np.zeros(0)
    d = xy[pairs[:, 0]] - xy[pairs[:, 1]]
    dist = np.hypot(d[:, 0], d[:, 1])
    if correction == "translation":
        w = (W * H) / np.maximum((W - np.abs(d[:, 0])) * (H - np.abs(d[:, 1])), 1e-9)
    else:
        w = np.ones(len(dist))
    return dist, w


def ripley(xy, radii, box=None, correction: str = "translation"):
    """Ripley's K (nm^2), L = sqrt(K / pi) and H = L - r for each radius. CSR gives K = pi r^2, H = 0."""
    xy = np.asarray(xy, float)
    radii = np.asarray(radii, float)
    box = box or bounding_box(xy)
    n = len(xy)
    if n < 2:
        raise ValueError("Ripley's functions need at least 2 points")
    A = (box[2] - box[0]) * (box[3] - box[1])
    dist, w = _weighted_pairs(xy, radii.max(), box, correction)
    order = np.argsort(dist)
    cum = np.concatenate([[0.0], np.cumsum(w[order])])
    k = 2 * cum[np.searchsorted(dist[order], radii, side="right")] * A / (n * (n - 1))
    L = np.sqrt(k / np.pi)
    return k, L, L - radii


def csr_envelope(n, box, radii, n_sim: int = 39, correction: str = "translation", seed: int = 0):
    """Pointwise 2.5 / 97.5 % quantiles (and mean) of H(r) for n uniformly random points in the same box."""
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = box
    hs = []
    for _ in range(n_sim):
        p = np.column_stack([rng.uniform(x0, x1, n), rng.uniform(y0, y1, n)])
        hs.append(ripley(p, radii, box, correction)[2])
    hs = np.array(hs)
    return np.quantile(hs, 0.025, axis=0), np.quantile(hs, 0.975, axis=0), hs.mean(axis=0)


def pair_correlation(xy, radii, box=None, correction: str = "translation"):
    """g(r) at ring centres for ring edges `radii` (length m+1 -> m values). CSR gives g = 1."""
    xy = np.asarray(xy, float)
    edges = np.asarray(radii, float)
    box = box or bounding_box(xy)
    n = len(xy)
    if n < 2:
        raise ValueError("pair correlation needs at least 2 points")
    A = (box[2] - box[0]) * (box[3] - box[1])
    dist, w = _weighted_pairs(xy, edges.max(), box, correction)
    hist, _ = np.histogram(dist, bins=edges, weights=w)
    ring = np.pi * (edges[1:] ** 2 - edges[:-1] ** 2)
    g = 2 * hist * A / (n * (n - 1) * ring)
    return 0.5 * (edges[1:] + edges[:-1]), g


def _pc_model(r, a_s, sigma, a_p, xi):
    return 1 + a_s * np.exp(-r ** 2 / (4 * sigma ** 2)) + a_p * np.exp(-r / xi)


def fit_pc_model(r, g, density: float, sigma: float | None = None) -> dict:
    """Fit g(r) = 1 + A_s exp(-r^2 / 4 sigma^2) + A_p exp(-r / xi).

    The first term is the self-correlation of repeated localisations of one molecule blurred by precision sigma; its
    amplitude gives the mean number of extra appearances per localisation, m = A_s 4 pi sigma^2 density. The second is
    molecular clustering with amplitude A_p and correlation length xi (nm). sigma is fitted when None."""
    r, g = np.asarray(r, float), np.asarray(g, float)
    ok = np.isfinite(g)
    r, g = r[ok], g[ok]
    s0 = sigma or 15.0
    if sigma is None:
        f = _pc_model
        p0, lo, hi = [max(g[0] - 1, 1.0), s0, 1.0, 50.0], [0, 1, 0, 2], [np.inf, 200, np.inf, 2000]
    else:
        def f(rr, a_s, a_p, xi):
            return _pc_model(rr, a_s, sigma, a_p, xi)
        p0, lo, hi = [max(g[0] - 1, 1.0), 1.0, 50.0], [0, 0, 2], [np.inf, np.inf, 2000]
    popt, _ = curve_fit(f, r, g, p0=p0, bounds=(lo, hi), maxfev=20000)
    if sigma is None:
        a_s, sig, a_p, xi = popt
    else:
        (a_s, a_p, xi), sig = popt, sigma
    return {"A_s": a_s, "sigma": sig, "A_p": a_p, "xi": xi, "m_repeats": a_s * 4 * np.pi * sig ** 2 * density,
            "fit": f(r, *popt), "r": r}


def self_term_shape(r, precisions, n_pairs: int = 4000, seed: int = 0):
    """Shape of the repeated-localisation term from measured precisions: for random pairs (i, j) the separation of two
    localisations of one molecule is Gaussian with per-axis variance p_i^2 + p_j^2, density
    exp(-r^2 / (2 v)) / (2 pi v). Returns the mean density at r (per nm^2), whose integral over the plane is 1."""
    rng = np.random.default_rng(seed)
    p = np.asarray(precisions, float)
    p = p[np.isfinite(p) & (p > 0)]
    v = (rng.choice(p, n_pairs) ** 2 + rng.choice(p, n_pairs) ** 2)[None, :]
    r = np.asarray(r, float)[:, None]
    return (np.exp(-r ** 2 / (2 * v)) / (2 * np.pi * v)).mean(axis=1)


def fit_pc_measured(r, g, density: float, precisions) -> dict:
    """g(r) = 1 + (m / density) shape(r) + A_p exp(-r / xi), with shape() from the measured precisions, so the
    blinking term has no free width and its amplitude is directly m (extra appearances per localisation)."""
    r, g = np.asarray(r, float), np.asarray(g, float)
    ok = np.isfinite(g)
    r, g = r[ok], g[ok]
    # average the shape over each ring (area-weighted), as the g(r) estimator does; rings assumed equally spaced
    half = 0.5 * (r[1] - r[0]) if len(r) > 1 else 1.0
    fine = np.linspace(max(r[0] - half, 0), r[-1] + half, 20 * len(r) + 1)
    sf = self_term_shape(fine, precisions)
    shape = np.array([np.average(sf[(fine >= c - half) & (fine <= c + half)],
                                 weights=fine[(fine >= c - half) & (fine <= c + half)] + 1e-9) for c in r])

    def f(rr, m, a_p, xi):
        return 1 + m / density * np.interp(rr, r, shape) + a_p * np.exp(-rr / xi)
    popt, _ = curve_fit(f, r, g, p0=[1.0, 1.0, 50.0], bounds=([0, 0, 2], [np.inf, np.inf, 2000]), maxfev=20000)
    m, a_p, xi = popt
    p = np.asarray(precisions, float)
    return {"m_repeats": m, "A_p": a_p, "xi": xi, "A_s": m / density * shape[0],
            "sigma": float(np.sqrt(np.mean(p[np.isfinite(p)] ** 2))), "fit": f(r, *popt), "r": r,
            "self": 1 + m / density * shape}
