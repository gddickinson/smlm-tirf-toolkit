"""Astigmatic 3-D localisation (Huang et al. 2008): a cylindrical lens makes the PSF elliptical, wider in x above
focus and wider in y below it, so the two widths encode the axial position z.

- `width_model(z, s0, c, d, A, B)`       sigma(z) = s0 sqrt(1 + u^2 + A u^3 + B u^4), u = (z - c) / d
- `fit_calibration(z, sx, sy)`           fit the model to widths measured on a bead z-stack (one curve per axis)
- `z_from_widths(sx, sy, cal, z_range)`  z minimising (sqrt sx - sqrt sx(z))^2 + (sqrt sy - sqrt sy(z))^2 on a fine
                                         grid (the square-root distance of Huang et al. 2008)
- `bead_stack(...)`, `astig_spots(...)`  synthetic calibration stack and test spots with known z
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit

from .core_psf import psf_model

TRUE_X = (1.3, -250.0, 400.0, 0.1, 0.05)  # s0 (px), c (nm), d (nm), A, B used by the synthetic data
TRUE_Y = (1.3, 250.0, 400.0, -0.1, 0.05)


def width_model(z, s0, c, d, A, B):
    u = (np.asarray(z, float) - c) / d
    return s0 * np.sqrt(np.maximum(1 + u ** 2 + A * u ** 3 + B * u ** 4, 1e-6))


def fit_calibration(z, sx, sy) -> dict:
    """Least-squares fit of width_model for each axis. Returns {"x": params, "y": params, "rms_x", "rms_y"}."""
    z = np.asarray(z, float)
    out = {}
    for key, s, sign in (("x", np.asarray(sx, float), -1), ("y", np.asarray(sy, float), 1)):
        ok = np.isfinite(s)
        c0 = z[ok][np.argmin(s[ok])]
        p0 = [np.nanmin(s), c0, 0.4 * np.ptp(z), 0.0, 0.0]
        popt, _ = curve_fit(width_model, z[ok], s[ok], p0=p0, maxfev=20000,
                            bounds=([0.3, z.min() - 1000, 50, -2, -1], [10, z.max() + 1000, 5000, 2, 2]))
        out[key] = popt
        out["rms_" + key] = float(np.sqrt(np.mean((width_model(z[ok], *popt) - s[ok]) ** 2)))
    return out


def z_from_widths(sx, sy, cal, z_range=(-600, 600), step=1.0):
    """z (nm) for each (sx, sy) pair; NaN when the best match is at the edge of z_range (outside calibration)."""
    zg = np.arange(z_range[0], z_range[1] + step, step)
    wx = np.sqrt(width_model(zg, *cal["x"]))
    wy = np.sqrt(width_model(zg, *cal["y"]))
    sx, sy = np.atleast_1d(sx), np.atleast_1d(sy)
    dist = (np.sqrt(sx)[:, None] - wx[None]) ** 2 + (np.sqrt(sy)[:, None] - wy[None]) ** 2
    j = np.argmin(dist, axis=1)
    z = zg[j]
    z = np.where((j == 0) | (j == len(zg) - 1), np.nan, z)
    return z, np.sqrt(dist[np.arange(len(j)), j])


def _render(x, y, n, bg, sx, sy, W, rng):
    theta = np.column_stack([x, y, n, bg, sx, sy])
    mu, _ = psf_model(theta, W, astig=True)
    return rng.poisson(mu).reshape(len(x), W, W).astype(float)


def bead_stack(z_min=-600, z_max=600, z_step=20, n_beads=4, photons=20000, bg=20, W=15, seed=0):
    """(stack (n_z, W + 12, (W + 12) * n_beads) photons, z values): beads side by side, scanned through focus."""
    rng = np.random.default_rng(seed)
    zs = np.arange(z_min, z_max + z_step, z_step, dtype=float)
    frames = []
    for z in zs:
        c = (W - 1) / 2
        rois = _render(c + rng.uniform(-.3, .3, n_beads), c + rng.uniform(-.3, .3, n_beads), np.full(n_beads, photons),
                       np.full(n_beads, bg), np.full(n_beads, width_model(z, *TRUE_X)),
                       np.full(n_beads, width_model(z, *TRUE_Y)), W, rng)
        pad = [np.pad(r, 6, constant_values=-1.0) for r in rois]
        canvas = np.concatenate(pad, axis=1)
        canvas = np.where(canvas < 0, rng.poisson(bg, canvas.shape), canvas)
        frames.append(canvas)
    return np.array(frames), zs


def astig_spots(n=500, photons=3000, bg=20, z_range=(-500, 500), W=15, seed=1):
    """Single-frame test spots (rois (n, W, W) photons) with true z (nm)."""
    rng = np.random.default_rng(seed)
    z = rng.uniform(*z_range, n)
    c = (W - 1) / 2
    rois = _render(c + rng.uniform(-.5, .5, n), c + rng.uniform(-.5, .5, n), np.full(n, photons), np.full(n, bg),
                   width_model(z, *TRUE_X), width_model(z, *TRUE_Y), W, rng)
    return rois, z
