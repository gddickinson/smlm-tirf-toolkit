"""Shared synthetic-imaging helpers (seeded, so demos and tests are reproducible).

- `spot_rois(...)`        random sub-pixel Gaussian spots in small ROIs (photons), with the true parameters
- `add_spot(img, ...)`    add one pixel-integrated Gaussian spot to an image in place
- `camera(photons, ...)`  Poisson shot noise -> optional EM gain -> read noise -> ADU with offset

Field-specific generators live in synth_smlm.py (blinking emitters, localisation lists, drift), synth_spt.py
(Brownian / confined / directed / switching tracks) and synth_count.py (photobleaching traces, DNA-PAINT kinetics).
"""
from __future__ import annotations

import numpy as np
from scipy.special import erf

from .core_psf import psf_model


def spot_rois(n_spots: int, photons: float, bg: float, sigma_px: float, W: int = 11, readnoise: float = 0.0,
              seed: int = 0):
    """K ROIs (photons) with a spot within +-0.5 px of the centre; returns (rois, truth (K, 5): x, y, N, b, s)."""
    rng = np.random.default_rng(seed)
    c = (W - 1) / 2.0
    truth = np.column_stack([c + rng.uniform(-0.5, 0.5, n_spots), c + rng.uniform(-0.5, 0.5, n_spots),
                             np.full(n_spots, float(photons)), np.full(n_spots, float(bg)),
                             np.full(n_spots, float(sigma_px))])
    mu, _ = psf_model(truth, W)
    img = rng.poisson(mu).astype(float)
    if readnoise > 0:
        img += rng.normal(0, readnoise, img.shape)
    return img.reshape(n_spots, W, W), truth


def add_spot(img: np.ndarray, x: float, y: float, photons: float, sx: float, sy: float | None = None,
             half: int | None = None) -> None:
    """Add a pixel-integrated Gaussian (x = column, y = row, px) to `img` in place."""
    sy = sx if sy is None else sy
    half = half or int(np.ceil(4 * max(sx, sy))) + 1
    r0, c0 = int(round(y)) - half, int(round(x)) - half
    rr = np.arange(r0, r0 + 2 * half + 1)
    cc = np.arange(c0, c0 + 2 * half + 1)
    keep_r = (rr >= 0) & (rr < img.shape[0])
    keep_c = (cc >= 0) & (cc < img.shape[1])
    if not keep_r.any() or not keep_c.any():
        return
    ex = 0.5 * (erf((cc - x + 0.5) / (np.sqrt(2) * sx)) - erf((cc - x - 0.5) / (np.sqrt(2) * sx)))
    ey = 0.5 * (erf((rr - y + 0.5) / (np.sqrt(2) * sy)) - erf((rr - y - 0.5) / (np.sqrt(2) * sy)))
    img[np.ix_(rr[keep_r], cc[keep_c])] += photons * np.outer(ey[keep_r], ex[keep_c])


def camera(photons: np.ndarray, rng: np.random.Generator, gain: float = 2.0, offset: float = 100.0,
           readnoise: float = 1.5, em_gain: float = 0.0) -> np.ndarray:
    """Expected photons -> camera counts (ADU). sCMOS-like by default; em_gain > 0 adds EMCCD gamma amplification
    (excess-noise factor ~ sqrt 2). ADU = gain (ADU per electron) x electrons + read noise + offset."""
    e = rng.poisson(np.clip(photons, 0, None)).astype(float)
    if em_gain > 0:
        e = np.where(e > 0, rng.gamma(np.maximum(e, 1e-9), em_gain), 0.0)
    return (e * gain + rng.normal(0, readnoise * gain, e.shape) + offset).astype(np.float32)


def to_photons(adu: np.ndarray, gain: float, offset: float, em_gain: float = 0.0) -> np.ndarray:
    """Invert the camera model on average: photons = (ADU - offset) / (gain x EM gain)."""
    return (np.asarray(adu, float) - offset) / (gain * (em_gain if em_gain > 0 else 1.0))
