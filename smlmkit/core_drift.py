"""Drift correction of localisation tables: redundant cross-correlation (RCC) and fiducial markers.

- `xcorr_shift(a, b, px)`             shift of image b relative to a (nm) from the FFT cross-correlation peak,
                                      refined to sub-pixel precision with a 2-D Gaussian (log-parabola) fit
- `rcc_drift(df, n_segments, px)`     Wang et al. (2014): images of time segments, shifts between ALL pairs,
                                      least-squares solve for the segment drifts with outlier rejection,
                                      cubic-spline interpolation to every frame
- `fiducial_drift(df, min_fraction)`  bright marks present in most frames: their mean trajectory is the drift
- `apply_drift(df, drift)`            subtract drift[frame] from x, y
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import CubicSpline

from .core_render import extent, render_hist


def xcorr_shift(a: np.ndarray, b: np.ndarray, px: float, max_shift_px: int | None = None):
    """(dx, dy) in nm such that b(x) ~ a(x - d): positive when b is displaced towards +x / +y."""
    fa, fb = np.fft.rfft2(a), np.fft.rfft2(b)
    cc = np.fft.fftshift(np.fft.irfft2(np.conj(fa) * fb, s=a.shape))
    cc = ndi.gaussian_filter(cc, 1.0)
    H, W = cc.shape
    cy, cx = H // 2, W // 2
    if max_shift_px:
        m = np.zeros_like(cc, bool)
        m[max(cy - max_shift_px, 1):cy + max_shift_px + 1, max(cx - max_shift_px, 1):cx + max_shift_px + 1] = True
        cc = np.where(m, cc, cc.min())
    iy, ix = np.unravel_index(np.argmax(cc), cc.shape)
    iy, ix = int(np.clip(iy, 1, H - 2)), int(np.clip(ix, 1, W - 2))

    def sub(lm, c0, lp):
        lm, c0, lp = (np.log(max(v, 1e-12)) for v in (lm, c0, lp))
        den = lm - 2 * c0 + lp
        return 0.0 if den >= 0 else 0.5 * (lm - lp) / den
    c = cc - cc.min() + 1e-9
    dy = iy - cy + sub(c[iy - 1, ix], c[iy, ix], c[iy + 1, ix])
    dx = ix - cx + sub(c[iy, ix - 1], c[iy, ix], c[iy, ix + 1])
    return dx * px, dy * px


def rcc_drift(df, n_segments: int = 10, px: float = 30.0, blur: float = 1.0, max_shift: float = 1000.0,
              outlier: float = 30.0):
    """Drift (n_frames, 2) in nm relative to the first segment, plus a diagnostics dict.

    For segments i < j the measured shift r_ij should equal d_j - d_i. The overdetermined system is solved by least
    squares; pairs whose residual exceeds `outlier` nm are dropped and the system re-solved (Wang et al. 2014)."""
    frames = df["frame"].to_numpy().astype(int)
    n_frames = int(frames.max()) + 1
    n_segments = int(max(2, min(n_segments, n_frames)))
    edges = np.linspace(0, n_frames, n_segments + 1).astype(int)
    box = extent(df, pad=max_shift)
    imgs = []
    for a, b in zip(edges[:-1], edges[1:]):
        m = (frames >= a) & (frames < b)
        imgs.append(ndi.gaussian_filter(render_hist(df["x"][m], df["y"][m], px, box), blur))
    pairs, shifts = [], []
    ms = int(np.ceil(max_shift / px))
    for i in range(n_segments):
        for j in range(i + 1, n_segments):
            pairs.append((i, j))
            shifts.append(xcorr_shift(imgs[i], imgs[j], px, ms))
    pairs, shifts = np.array(pairs), np.array(shifts)
    A = np.zeros((len(pairs), n_segments - 1))
    for k, (i, j) in enumerate(pairs):
        if j > 0:
            A[k, j - 1] += 1
        if i > 0:
            A[k, i - 1] -= 1
    keep = np.ones(len(pairs), bool)
    for _ in range(n_segments):
        sol, *_ = np.linalg.lstsq(A[keep], shifts[keep], rcond=None)
        resid = np.hypot(*(A @ sol - shifts).T)
        bad = keep & (resid > outlier)
        if not bad.any():
            break
        worst = np.argmax(np.where(keep, resid, -1))
        keep[worst] = False
        if np.linalg.matrix_rank(A[keep]) < n_segments - 1:
            keep[worst] = True
            break
    seg = np.vstack([[0.0, 0.0], sol])
    centres = 0.5 * (edges[:-1] + edges[1:] - 1)
    t = np.arange(n_frames)
    drift = np.column_stack([CubicSpline(centres, seg[:, k], bc_type="natural")(t) for k in range(2)])
    d0 = drift[0].copy()
    drift -= d0
    return drift, {"segment_frames": centres, "segment_drift": seg - d0,
                   "n_pairs": len(pairs), "n_rejected": int((~keep).sum()), "residual_nm": float(np.median(resid))}


def fiducial_drift(df, min_fraction: float = 0.8, radius: float = 300.0, smooth_frames: int = 5):
    """Drift from fiducial markers that appear in at least `min_fraction` of frames.

    Candidates are maxima of localisation counts in (3 x radius)-wide neighbourhoods. In each frame the fiducial is
    the brightest localisation (or, without photons, the nearest) within `radius` of its previous position, so
    nearby sample molecules are ignored. Each fiducial track minus its mean is averaged and smoothed."""
    frames = df["frame"].to_numpy().astype(int)
    n_frames = int(frames.max()) + 1
    xy = df[["x", "y"]].to_numpy()
    w = df["photons"].to_numpy(float) if "photons" in df else None
    box = extent(df, pad=radius)
    img = ndi.uniform_filter(render_hist(xy[:, 0], xy[:, 1], radius, box), 3, mode="constant") * 9
    peaks = (img == ndi.maximum_filter(img, 5)) & (img >= min_fraction * n_frames)
    order = np.argsort(frames, kind="stable")
    starts = np.searchsorted(frames[order], np.arange(n_frames + 1))
    tracks, centres = [], []
    for r, c in np.argwhere(peaks):
        pos = np.array([box[0] + (c + 0.5) * radius, box[1] + (r + 0.5) * radius])
        near0 = np.nonzero(np.hypot(*(xy - pos).T) < 2 * radius)[0]
        if len(near0) == 0:
            continue
        # start from the localisation nearest the candidate's densest point (the brightest one if photons are known)
        pos = xy[near0[np.argmax(w[near0])]] if w is not None else np.median(xy[near0], axis=0)
        tr = np.full((n_frames, 2), np.nan)
        for f in range(n_frames):
            idx = order[starts[f]:starts[f + 1]]
            if len(idx) == 0:
                continue
            d = np.hypot(*(xy[idx] - pos).T)
            near = d < radius
            if not near.any():
                continue
            j = idx[near][np.argmax(w[idx][near])] if w is not None else idx[near][np.argmin(d[near])]
            tr[f] = pos = xy[j]
        ok = np.isfinite(tr[:, 0])
        jumps = np.hypot(*np.diff(tr[ok], axis=0).T) if ok.sum() > 2 else np.array([np.inf])
        # a real fiducial moves only by drift + its own precision between frames; sample regions jump around
        centre = np.nanmean(tr, axis=0)
        duplicate = any(np.hypot(*(centre - c)) < radius for c in centres)
        if ok.mean() >= min_fraction and np.median(jumps) < 0.2 * radius and not duplicate:
            centres.append(centre)
            tracks.append(tr - np.nanmean(tr, axis=0))
    if not tracks:
        raise ValueError("no fiducials found: lower min_fraction or use RCC")
    drift = np.nanmean(np.array(tracks), axis=0)
    t = np.arange(n_frames)
    for d in range(2):
        ok = np.isfinite(drift[:, d])
        drift[:, d] = np.interp(t, t[ok], drift[ok, d])
        if smooth_frames > 1:
            drift[:, d] = ndi.uniform_filter1d(drift[:, d], smooth_frames, mode="nearest")
    drift -= drift[0]
    return drift, {"n_fiducials": len(tracks)}


def apply_drift(df, drift):
    out = df.copy()
    f = out["frame"].to_numpy().astype(int)
    f = np.clip(f, 0, len(drift) - 1)
    out["x"] = out["x"] - drift[f, 0]
    out["y"] = out["y"] - drift[f, 1]
    return out


def drift_error(est, true):
    """RMS difference (nm) after removing the constant offset (drift is only defined up to a constant)."""
    d = est - true
    d = d - d.mean(axis=0)
    return float(np.sqrt((d ** 2).sum(axis=1).mean()))
