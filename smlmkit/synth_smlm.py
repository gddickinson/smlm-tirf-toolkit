"""Synthetic single-molecule localisation data with ground truth (all lengths in nm unless stated).

Coordinate convention used everywhere in the package: the image origin is the top-left corner of the first pixel, so
the centre of pixel (row i, column j) is at x = (j + 0.5) * pixel, y = (i + 0.5) * pixel.

- structures: `rings`, `filaments`, `clusters` -> emitter positions (n, 2)
- `blink_matrix` photoswitching Markov chain (off <-> on, bleaching) -> on[emitter, frame]
- `simulate_locs` localisation list (frame, x, y, photons, precision, emitter) with optional drift, fast
- `simulate_movie` camera frames (ADU) of blinking emitters with Poisson + read noise, plus the true on-events
- `drift_curve` smooth known drift (x, y) per frame
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .core_psf import mortensen_mle_sd
from .synth import add_spot, camera


def rings(n_rings=12, radius=150.0, per_ring=24, fov=6400.0, jitter=5.0, seed=0, margin=600.0):
    """Ring-shaped structures (e.g. nuclear-pore-like) at non-overlapping random centres."""
    rng = np.random.default_rng(seed)
    centres = []
    for _ in range(20000):
        if len(centres) >= n_rings:
            break
        c = rng.uniform(margin, fov - margin, 2)
        if all(np.hypot(*(c - d)) > 3 * radius for d in centres):
            centres.append(c)
    pts = []
    for c in centres:
        a = rng.uniform(0, 2 * np.pi, per_ring)
        pts.append(c + radius * np.column_stack([np.cos(a), np.sin(a)]) + rng.normal(0, jitter, (per_ring, 2)))
    return np.vstack(pts)


def filaments(n_fil=6, fov=6400.0, spacing=8.0, persistence=3000.0, seed=0, margin=300.0):
    """Worm-like curves (microtubule-like) sampled every `spacing` nm."""
    rng = np.random.default_rng(seed)
    pts = []
    for _ in range(n_fil):
        p = rng.uniform(margin, fov - margin, 2)
        ang = rng.uniform(0, 2 * np.pi)
        for _ in range(int(fov * 1.5 / spacing)):
            ang += rng.normal(0, np.sqrt(spacing / persistence))
            p = p + spacing * np.array([np.cos(ang), np.sin(ang)])
            if not (0 < p[0] < fov and 0 < p[1] < fov):
                break
            pts.append(p.copy())
    return np.array(pts).reshape(-1, 2)


def clusters(n_clusters=30, sigma_c=40.0, per_cluster=15, n_background=200, fov=6400.0, seed=0, margin=300.0):
    """Gaussian nanoclusters plus uniformly scattered molecules. Returns (positions, label) with label -1 = none."""
    rng = np.random.default_rng(seed)
    centres = rng.uniform(margin, fov - margin, (n_clusters, 2))
    pts, lab = [], []
    for k, c in enumerate(centres):
        n = max(2, rng.poisson(per_cluster))
        pts.append(c + rng.normal(0, sigma_c, (n, 2)))
        lab += [k] * n
    pts.append(rng.uniform(0, fov, (n_background, 2)))
    lab += [-1] * n_background
    return np.vstack(pts), np.array(lab)


def drift_curve(n_frames, amp=(120.0, -80.0), wobble=30.0, seed=0):
    """Smooth stage drift (nm) per frame: a slow linear-ish trend plus a gentle oscillation."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n_frames)
    ph = rng.uniform(0, 2 * np.pi, 2)
    dx = amp[0] * t ** 1.3 + wobble * np.sin(2 * np.pi * 1.5 * t + ph[0])
    dy = amp[1] * t + wobble * np.sin(2 * np.pi * 1.0 * t + ph[1])
    return np.column_stack([dx - dx[0], dy - dy[0]])


def blink_matrix(n_emit, n_frames, p_on=0.002, p_off=0.5, p_bleach=0.02, seed=0, start_on=False):
    """Two-state photoswitching with irreversible bleaching from the on state, per frame. Returns bool (n_emit, T)."""
    rng = np.random.default_rng(seed)
    on = np.zeros((n_emit, n_frames), bool)
    state = np.full(n_emit, 1 if start_on else 0)  # 0 off, 1 on, 2 bleached
    for f in range(n_frames):
        r = rng.random(n_emit)
        turn_on = (state == 0) & (r < p_on)
        bleach = (state == 1) & (r < p_bleach)
        turn_off = (state == 1) & (r >= p_bleach) & (r < p_bleach + p_off)
        state = np.where(turn_on, 1, state)
        state = np.where(bleach, 2, np.where(turn_off, 0, state))
        on[:, f] = state == 1
    return on


def precision_nm(photons, psf_sigma=120.0, pixel=100.0, bg=10.0):
    """Expected MLE localisation precision (nm) for each photon count (Mortensen formula on a lookup grid)."""
    grid = np.geomspace(20, 1e5, 60)
    sd = mortensen_mle_sd(grid, bg, psf_sigma, pixel)
    return np.interp(np.log(np.clip(photons, 20, 1e5)), np.log(grid), sd)


def simulate_locs(emitters, n_frames=4000, p_on=0.0015, p_off=0.5, p_bleach=0.02, photons=2000.0,
                  psf_sigma=120.0, pixel=100.0, bg=10.0, drift=None, seed=0):
    """Localisation list of blinking emitters (each on-frame gives one localisation with realistic precision).

    Returns DataFrame: frame, x, y, photons, precision, emitter (true id), x_true, y_true (before drift)."""
    rng = np.random.default_rng(seed)
    emitters = np.asarray(emitters, float)
    on = blink_matrix(len(emitters), n_frames, p_on, p_off, p_bleach, seed=seed + 1)
    em, fr = np.nonzero(on)
    n = rng.gamma(3.0, photons / 3.0, len(em))
    prec = precision_nm(n, psf_sigma, pixel, bg)
    xy = emitters[em] + rng.normal(0, 1, (len(em), 2)) * prec[:, None]
    if drift is not None:
        xy = xy + drift[fr]
    df = pd.DataFrame({"frame": fr, "x": xy[:, 0], "y": xy[:, 1], "photons": n, "precision": prec,
                       "emitter": em, "x_true": emitters[em, 0], "y_true": emitters[em, 1]})
    return df.sort_values(["frame", "emitter"]).reset_index(drop=True)


def simulate_movie(emitters, n_frames=200, shape=(64, 64), pixel=100.0, psf_sigma=120.0, photons=1500.0, bg=15.0,
                   p_on=0.02, p_off=0.5, p_bleach=0.03, gain=2.0, offset=100.0, readnoise=1.5, drift=None, seed=0):
    """Camera movie (T, H, W) in ADU and the true on-events (frame, emitter, x, y [nm], photons)."""
    rng = np.random.default_rng(seed)
    emitters = np.asarray(emitters, float)
    on = blink_matrix(len(emitters), n_frames, p_on, p_off, p_bleach, seed=seed + 1)
    s_px = psf_sigma / pixel
    movie = np.empty((n_frames,) + tuple(shape), np.float32)
    rows = []
    for f in range(n_frames):
        img = np.full(shape, float(bg))
        for e in np.nonzero(on[:, f])[0]:
            x, y = emitters[e] + (drift[f] if drift is not None else 0.0)
            n = rng.gamma(4.0, photons / 4.0)
            add_spot(img, x / pixel - 0.5, y / pixel - 0.5, n, s_px)
            rows.append((f, e, x, y, n))
        movie[f] = camera(img, rng, gain=gain, offset=offset, readnoise=readnoise)
    truth = pd.DataFrame(rows, columns=["frame", "emitter", "x", "y", "photons"])
    return movie, truth
