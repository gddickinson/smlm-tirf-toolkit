"""From camera frames to a localisation table: candidate detection, ROI extraction, Gaussian fitting, unit conversion.

- `detect_candidates(frame, sigma_px, threshold)`  difference-of-Gaussians filter + local maxima above
                                                    `threshold` x robust noise SD; returns (row, col) integer peaks
- `extract_rois(frame, peaks, W)`                   W x W windows around peaks (peaks too close to the border dropped)
- `localize_movie(movie, ...)`                      the whole pipeline -> DataFrame frame, x, y (nm), photons, bg,
                                                    sigma, precision (CRLB, nm)
- `match_to_truth(locs, truth, radius)`             one-to-one matching per frame -> (pairs, recall, precision)
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

from .core_psf import fit_rois


def robust_sd(a: np.ndarray) -> float:
    a = np.asarray(a, float).ravel()
    return float(1.4826 * np.median(np.abs(a - np.median(a)))) or 1.0


def detect_candidates(frame: np.ndarray, sigma_px: float = 1.2, threshold: float = 5.0,
                      min_dist: int = 2) -> np.ndarray:
    """Peaks of a difference-of-Gaussians (sigma, 3 sigma) band-pass above threshold x MAD noise.
    Returns (k, 2) integer (row, col)."""
    f = np.asarray(frame, float)
    dog = ndi.gaussian_filter(f, sigma_px) - ndi.gaussian_filter(f, 3 * sigma_px)
    noise = robust_sd(dog)
    size = 2 * int(min_dist) + 1
    peaks = (dog == ndi.maximum_filter(dog, size=size)) & (dog > threshold * noise)
    return np.argwhere(peaks)


def extract_rois(frame: np.ndarray, peaks: np.ndarray, W: int = 9):
    """W x W windows centred on each peak; returns (rois (k, W, W), corners (k, 2) row0, col0) for peaks inside."""
    h = W // 2
    H, Wd = frame.shape
    peaks = np.asarray(peaks, int).reshape(-1, 2)
    ok = (peaks[:, 0] >= h) & (peaks[:, 0] < H - h) & (peaks[:, 1] >= h) & (peaks[:, 1] < Wd - h)
    peaks = peaks[ok]
    if len(peaks) == 0:
        return np.zeros((0, W, W)), np.zeros((0, 2), int)
    r = peaks[:, 0, None, None] + np.arange(-h, h + 1)[None, :, None]
    c = peaks[:, 1, None, None] + np.arange(-h, h + 1)[None, None, :]
    return frame[r, c], peaks - h


def localize_movie(movie: np.ndarray, pixel: float = 100.0, sigma_px: float = 1.2, threshold: float = 5.0,
                   method: str = "mle", gain: float = 2.0, offset: float = 100.0, readnoise: float = 1.5,
                   W: int | None = None, fit_sigma: bool = True) -> pd.DataFrame:
    """Detect and fit every frame. Camera counts are converted to photons with (ADU - offset) / gain first.

    Returns DataFrame frame, x, y (nm; origin = corner of the first pixel), photons, bg (photons/px), sigma (nm),
    precision (nm; CRLB of x and y averaged), fit_ok."""
    movie = np.asarray(movie, float)
    if movie.ndim == 2:
        movie = movie[None]
    W = W or (2 * int(np.ceil(3 * sigma_px)) + 1)
    W = max(W, 5)
    cols = {k: [] for k in ("frame", "x", "y", "photons", "bg", "sigma", "precision", "fit_ok")}
    phot = (movie - offset) / gain
    all_rois, all_corners, all_frames = [], [], []
    for f, raw in enumerate(movie):
        peaks = detect_candidates(raw, sigma_px, threshold)
        rois, corners = extract_rois(phot[f], peaks, W)
        all_rois.append(rois)
        all_corners.append(corners)
        all_frames.append(np.full(len(rois), f))
    rois = np.concatenate(all_rois) if all_rois else np.zeros((0, W, W))
    if len(rois) == 0:
        return pd.DataFrame({k: [] for k in cols})
    corners = np.concatenate(all_corners)
    frames = np.concatenate(all_frames)
    fit = fit_rois(rois, method=method, sigma=sigma_px, fit_sigma=fit_sigma, readnoise=readnoise)
    xs = (corners[:, 1] + fit["x"] + 0.5) * pixel
    ys = (corners[:, 0] + fit["y"] + 0.5) * pixel
    ok = fit["converged"] & (fit["s"] > 0.5 * sigma_px) & (fit["s"] < 2.5 * sigma_px) & (fit["N"] > 0)
    return pd.DataFrame({"frame": frames, "x": xs, "y": ys, "photons": fit["N"], "bg": fit["b"],
                         "sigma": fit["s"] * pixel,
                         "precision": 0.5 * (fit["crlb_x"] + fit["crlb_y"]) * pixel, "fit_ok": ok})


def match_to_truth(locs: pd.DataFrame, truth: pd.DataFrame, radius: float = 200.0):
    """Hungarian matching of localisations to true on-emitters frame by frame within `radius` nm.

    Returns (pairs DataFrame with dx, dy, photons_true, photons_fit, precision; recall; precision_frac)."""
    out = []
    n_match = 0
    for f, t in truth.groupby("frame"):
        lf = locs[locs["frame"] == f]
        if len(lf) == 0:
            continue
        tree = cKDTree(t[["x", "y"]].to_numpy())
        d = np.full((len(lf), len(t)), 1e9)
        q = tree.query_ball_point(lf[["x", "y"]].to_numpy(), radius)
        lx = lf[["x", "y"]].to_numpy()
        tx = t[["x", "y"]].to_numpy()
        for i, js in enumerate(q):
            for j in js:
                d[i, j] = np.hypot(*(lx[i] - tx[j]))
        ri, ci = linear_sum_assignment(d)
        keep = d[ri, ci] < radius
        for i, j in zip(ri[keep], ci[keep]):
            out.append((f, lx[i, 0] - tx[j, 0], lx[i, 1] - tx[j, 1], t["photons"].iloc[j],
                        lf["photons"].iloc[i], lf["precision"].iloc[i]))
        n_match += int(keep.sum())
    pairs = pd.DataFrame(out, columns=["frame", "dx", "dy", "photons_true", "photons_fit", "precision"])
    recall = n_match / max(len(truth), 1)
    prec = n_match / max(len(locs), 1)
    return pairs, recall, prec
