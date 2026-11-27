"""Super-resolution optical fluctuation imaging (SOFI; Dertinger et al. 2009, 2010).

Independently blinking emitters produce intensity fluctuations; the n-th order cumulant of each pixel's time trace
keeps only fluctuations that are correlated, and the PSF enters raised to the n-th power, so the effective PSF width
shrinks by sqrt(n) (2nd order: sqrt 2). Using a time lag of >= 1 frame removes uncorrelated shot noise; pairing
neighbouring pixels (cross-cumulants) gives extra "virtual" pixels on a finer grid.

- `sofi2_auto(movie, lag)`      AC2: <dF(r, t) dF(r, t + lag)>, same grid
- `sofi2_cross(movie, lag)`     XC2 on a 2x grid: diagonal pixels = AC2, in-between pixels = cross-cumulants of the
                                two neighbours, divided by the PSF-dependent distance factor estimated from the data
- `fit_gaussian_width(img, x, y, half)`   2-D Gaussian fit around a point (for measuring the PSF width)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit


def _fluct(movie):
    m = np.asarray(movie, float)
    return m - m.mean(axis=0, keepdims=True)


def sofi2_auto(movie, lag: int = 1) -> np.ndarray:
    d = _fluct(movie)
    if d.shape[0] <= lag:
        raise ValueError("movie must have more frames than the time lag")
    return (d[:-lag] * d[lag:]).mean(axis=0) if lag else (d * d).mean(axis=0)


def sofi2_cross(movie, lag: int = 1) -> np.ndarray:
    """2x-upsampled second-order cross-cumulant image (H*2-1, W*2-1)."""
    d = _fluct(movie)
    a, b = d[:-lag], d[lag:]
    H, W = d.shape[1:]
    out = np.zeros((2 * H - 1, 2 * W - 1))
    out[::2, ::2] = (a * b).mean(axis=0)
    # horizontal, vertical and diagonal neighbour pairs (symmetrised over time order)
    hx = 0.5 * ((a[:, :, :-1] * b[:, :, 1:]).mean(0) + (a[:, :, 1:] * b[:, :, :-1]).mean(0))
    vy = 0.5 * ((a[:, :-1, :] * b[:, 1:, :]).mean(0) + (a[:, 1:, :] * b[:, :-1, :]).mean(0))
    dg = 0.25 * ((a[:, :-1, :-1] * b[:, 1:, 1:]).mean(0) + (a[:, 1:, 1:] * b[:, :-1, :-1]).mean(0)
                 + (a[:, :-1, 1:] * b[:, 1:, :-1]).mean(0) + (a[:, 1:, :-1] * b[:, :-1, 1:]).mean(0))
    # distance factor: a cross-cumulant at pixel separation d is attenuated by exp(-d^2 / (4 s^2)); estimate it
    # from the ratio of the mean cross- and auto-cumulant energy so virtual pixels match real ones in brightness
    ac = out[::2, ::2]
    pos = ac > np.percentile(ac, 90)
    fx = np.clip(np.mean(hx[pos[:, :-1]]) / max(np.mean(ac[pos]), 1e-12), 0.05, 1.0) if pos.any() else 1.0
    fy = np.clip(np.mean(vy[pos[:-1, :]]) / max(np.mean(ac[pos]), 1e-12), 0.05, 1.0) if pos.any() else 1.0
    out[::2, 1::2] = hx / fx
    out[1::2, ::2] = vy / fy
    out[1::2, 1::2] = dg / (fx * fy)
    return out


def _g2(xy, a, x0, y0, s, b):
    x, y = xy
    return (a * np.exp(-((x - x0) ** 2 + (y - y0) ** 2) / (2 * s ** 2)) + b).ravel()


def fit_gaussian_width(img, x, y, half: int = 4) -> float:
    """Sigma (px of `img`) of a symmetric 2-D Gaussian fitted in a (2 half + 1)^2 window centred near (x, y)."""
    r0, c0 = int(round(y)), int(round(x))
    win = img[max(r0 - half, 0):r0 + half + 1, max(c0 - half, 0):c0 + half + 1]
    yy, xx = np.mgrid[: win.shape[0], : win.shape[1]]
    p0 = [win.max() - win.min(), win.shape[1] / 2, win.shape[0] / 2, 1.5, win.min()]
    try:
        popt, _ = curve_fit(_g2, (xx, yy), win.ravel(), p0=p0, maxfev=5000)
    except RuntimeError:
        return np.nan
    return float(abs(popt[3]))
