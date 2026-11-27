"""Rendering localisations into images, and Fourier ring correlation (FRC) resolution.

- `extent(df, pad)`                       bounding box (x0, y0, x1, y1) in nm
- `render_hist(x, y, px, box)`            2-D histogram (counts per super-resolution pixel)
- `render_gauss(x, y, sigma, px, box)`    each localisation drawn as a normalised Gaussian of its own precision
                                          (grouped into precision bins and blurred per bin, so it stays fast)
- `frc_curve(img1, img2)`                 FRC(q) over rings in Fourier space
- `frc_resolution(df, px, split, ...)`    split localisations into two halves, render, FRC, smooth, 1/7 threshold
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi


def extent(df, pad: float = 0.0):
    return (float(df["x"].min()) - pad, float(df["y"].min()) - pad, float(df["x"].max()) + pad,
            float(df["y"].max()) + pad)


def _shape(box, px):
    x0, y0, x1, y1 = box
    return max(1, int(np.ceil((y1 - y0) / px))), max(1, int(np.ceil((x1 - x0) / px)))


def render_hist(x, y, px: float, box) -> np.ndarray:
    """Counts per pixel (rows = y). Points outside the box are ignored."""
    H, W = _shape(box, px)
    x0, y0 = box[0], box[1]
    img, _, _ = np.histogram2d(np.asarray(y), np.asarray(x), bins=(H, W),
                               range=((y0, y0 + H * px), (x0, x0 + W * px)))
    return img


def render_gauss(x, y, sigma, px: float, box, n_bins: int = 8, min_sigma: float = 0.0) -> np.ndarray:
    """Sum of unit-area Gaussians, one per localisation, with width = its precision (nm)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    sigma = np.broadcast_to(np.asarray(sigma, float), x.shape)
    sigma = np.maximum(sigma, min_sigma)
    img = np.zeros(_shape(box, px))
    if len(x) == 0:
        return img
    edges = np.unique(np.quantile(sigma, np.linspace(0, 1, n_bins + 1)))
    which = np.clip(np.searchsorted(edges, sigma, side="right") - 1, 0, max(len(edges) - 2, 0))
    for k in np.unique(which):
        m = which == k
        h = render_hist(x[m], y[m], px, box)
        img += ndi.gaussian_filter(h, float(np.median(sigma[m])) / px, mode="constant")
    return img


def _ring_index(shape):
    H, W = shape
    fy = np.fft.fftfreq(H)[:, None]
    fx = np.fft.fftfreq(W)[None, :]
    r = np.sqrt(fx ** 2 + fy ** 2)  # cycles per pixel
    n = min(H, W)
    ring = np.round(r * n).astype(int)  # ring k <-> spatial frequency k / n cycles per pixel
    return ring, n


def frc_curve(img1: np.ndarray, img2: np.ndarray):
    """FRC(q) = sum F1 F2* / sqrt(sum |F1|^2 sum |F2|^2) over rings. Returns (q in cycles/px, frc, n per ring)."""
    H, W = img1.shape
    win = np.outer(np.hanning(H), np.hanning(W)) ** 0.5  # soften edges (avoid cross artefacts)
    f1, f2 = np.fft.fft2(img1 * win), np.fft.fft2(img2 * win)
    ring, n = _ring_index(img1.shape)
    kmax = n // 2
    m = ring <= kmax
    num = np.bincount(ring[m], (f1 * np.conj(f2)).real[m], kmax + 1)
    d1 = np.bincount(ring[m], (np.abs(f1) ** 2)[m], kmax + 1)
    d2 = np.bincount(ring[m], (np.abs(f2) ** 2)[m], kmax + 1)
    cnt = np.bincount(ring[m], minlength=kmax + 1)
    frc = num / np.sqrt(np.maximum(d1 * d2, 1e-30))
    q = np.arange(kmax + 1) / n
    return q, frc, cnt


def smooth(y, width: int = 5):
    if width <= 1:
        return np.asarray(y, float)
    k = np.ones(width) / width
    yp = np.pad(np.asarray(y, float), width // 2, mode="edge")
    return np.convolve(yp, k, mode="valid")[: len(y)]


def threshold_crossing(q, frc, threshold: float = 1 / 7, q_min: float = 0.0):
    """First spatial frequency above q_min where the (smoothed) FRC falls below the threshold; None if never."""
    for i in range(1, len(q)):
        if q[i] > q_min and frc[i] < threshold <= frc[i - 1]:
            t = (frc[i - 1] - threshold) / (frc[i - 1] - frc[i])
            return q[i - 1] + t * (q[i] - q[i - 1])
    return None


def split_halves(df, split: str = "blocks", block: int = 50, seed: int = 0) -> np.ndarray:
    """Boolean mask for half A. 'random': each localisation independently; 'blocks': alternating random blocks
    of `block` frames, so repeated localisations of one blink stay in the same half (Nieuwenhuizen et al. 2013)."""
    rng = np.random.default_rng(seed)
    if split == "random":
        return rng.random(len(df)) < 0.5
    b = (df["frame"].to_numpy() // max(block, 1)).astype(int)
    ub = np.unique(b)
    assign = dict(zip(ub, rng.random(len(ub)) < 0.5))
    return np.array([assign[k] for k in b], bool)


def frc_resolution(df, px: float = 5.0, split: str = "blocks", block: int = 50, smooth_width: int = 7,
                   threshold: float = 1 / 7, n_repeats: int = 3, seed: int = 0) -> dict:
    """FRC resolution (nm) of a localisation table, averaged over `n_repeats` random splits."""
    if len(df) < 20:
        raise ValueError("FRC needs at least 20 localisations")
    box = extent(df, pad=2 * px)
    curves, res = [], []
    for k in range(n_repeats):
        a = split_halves(df, split, block, seed + k)
        i1 = render_hist(df["x"][a], df["y"][a], px, box)
        i2 = render_hist(df["x"][~a], df["y"][~a], px, box)
        q, frc, _ = frc_curve(i1, i2)
        fs = smooth(frc, smooth_width)
        curves.append(fs)
        qc = threshold_crossing(q, fs, threshold, q_min=2.0 / len(q) / 2)
        res.append(px / qc if qc else np.nan)
    fs = np.mean(curves, axis=0)
    qc = threshold_crossing(q, fs, threshold, q_min=2.0 / len(q) / 2)
    return {"q_per_nm": q / px, "frc": fs, "resolution": px / qc if qc else np.nan,
            "repeats": np.array(res), "px": px}
