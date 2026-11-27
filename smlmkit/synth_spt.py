"""Synthetic single-particle trajectories with ground truth (positions in um, time in s).

- `brownian(n, steps, D, dt, sigma)`             free 2-D diffusion with localisation error sigma (um)
- `confined(n, steps, D, R, dt, sigma)`          diffusion inside a reflecting disc of radius R
- `directed(n, steps, D, v, dt, sigma)`          diffusion plus constant drift velocity v (um/s)
- `fbm(n, steps, D_alpha, alpha, dt, sigma)`     fractional Brownian motion (anomalous exponent alpha), exact
                                                 Cholesky sampling of the increment covariance
- `switching(n, steps, D, P, dt, sigma)`         two-state Markov switching of D (for HMM tests); returns states
- `detections(tracks, p_miss, n_false, box)`     flatten to a detection table with missed detections and false
                                                 positives, keeping true identities (false positives get -1-k)
A track table has columns track, frame, t, x, y (and motion/state where relevant).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _table(xy_list, dt, extra=None):
    rows = []
    for k, xy in enumerate(xy_list):
        n = len(xy)
        d = {"track": np.full(n, k), "frame": np.arange(n), "t": np.arange(n) * dt, "x": xy[:, 0], "y": xy[:, 1]}
        if extra:
            for key, val in extra[k].items():
                d[key] = val
        rows.append(pd.DataFrame(d))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame(columns=["track", "frame", "t", "x", "y"])


def brownian(n=50, steps=100, D=0.5, dt=0.02, sigma=0.03, seed=0, start=None):
    rng = np.random.default_rng(seed)
    out = []
    for k in range(n):
        x0 = rng.uniform(0, 20, 2) if start is None else np.asarray(start[k], float)
        path = x0 + np.cumsum(np.vstack([[0, 0], rng.normal(0, np.sqrt(2 * D * dt), (steps - 1, 2))]), axis=0)
        out.append(path + rng.normal(0, sigma, path.shape))
    return _table(out, dt)


def confined(n=50, steps=100, D=0.5, R=0.2, dt=0.02, sigma=0.03, seed=0, substeps=20):
    """Reflecting disc; sub-stepping keeps reflections accurate when sqrt(4 D dt) is comparable to R."""
    rng = np.random.default_rng(seed)
    out = []
    h = dt / substeps
    for _ in range(n):
        c = rng.uniform(0, 20, 2)
        p = rng.uniform(-R, R, 2) * 0.5
        path = [p.copy()]
        for _ in range(steps - 1):
            for _ in range(substeps):
                q = p + rng.normal(0, np.sqrt(2 * D * h), 2)
                r = np.hypot(*q)
                if r > R:  # mirror back inside
                    q = q * (2 * R - r) / r
                p = q
            path.append(p.copy())
        path = c + np.array(path)
        out.append(path + rng.normal(0, sigma, path.shape))
    return _table(out, dt)


def directed(n=50, steps=100, D=0.1, v=1.0, dt=0.02, sigma=0.03, seed=0):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        ang = rng.uniform(0, 2 * np.pi)
        vel = v * np.array([np.cos(ang), np.sin(ang)])
        inc = rng.normal(0, np.sqrt(2 * D * dt), (steps - 1, 2)) + vel * dt
        path = rng.uniform(0, 20, 2) + np.cumsum(np.vstack([[0, 0], inc]), axis=0)
        out.append(path + rng.normal(0, sigma, path.shape))
    return _table(out, dt)


def fbm(n=50, steps=100, D_alpha=0.3, alpha=0.6, dt=0.02, sigma=0.0, seed=0):
    """MSD(t) = 4 D_alpha t^alpha exactly (per axis variance 2 D_alpha t^alpha)."""
    rng = np.random.default_rng(seed)
    k = np.arange(steps - 1)
    t = dt
    # autocovariance of fractional Gaussian noise increments, per axis
    gam = D_alpha * t ** alpha * (np.abs(k + 1) ** alpha - 2 * np.abs(k) ** alpha + np.abs(k - 1) ** alpha)
    C = gam[np.abs(k[:, None] - k[None, :])]
    L = np.linalg.cholesky(C + 1e-12 * np.eye(len(k)))
    out = []
    for _ in range(n):
        inc = (L @ rng.normal(size=(len(k), 2)))
        path = rng.uniform(0, 20, 2) + np.cumsum(np.vstack([[0, 0], inc]), axis=0)
        out.append(path + rng.normal(0, sigma, path.shape) if sigma else path)
    return _table(out, dt)


def switching(n=60, steps=150, D=(0.05, 0.8), P=((0.95, 0.05), (0.1, 0.9)), dt=0.02, sigma=0.02, seed=0):
    """Hidden two-state Markov chain of diffusion coefficients; column `state` is the state of the step that ends
    at each frame (first frame of a track: state of its first step)."""
    rng = np.random.default_rng(seed)
    P = np.asarray(P, float)
    D = np.asarray(D, float)
    pi = np.linalg.matrix_power(P, 100)[0]
    out, extra = [], []
    for _ in range(n):
        s = [rng.choice(len(D), p=pi)]
        for _ in range(steps - 2):
            s.append(rng.choice(len(D), p=P[s[-1]]))
        s = np.array(s)
        inc = rng.normal(0, 1, (steps - 1, 2)) * np.sqrt(2 * D[s] * dt)[:, None]
        path = rng.uniform(0, 20, 2) + np.cumsum(np.vstack([[0, 0], inc]), axis=0)
        out.append(path + rng.normal(0, sigma, path.shape))
        extra.append({"state": np.r_[s[0], s]})
    return _table(out, dt, extra)


def detections(tracks: pd.DataFrame, p_miss=0.05, n_false=0, box=(0, 0, 20, 20), seed=0) -> pd.DataFrame:
    """Detection table frame, x, y, true_id (false positives get unique negative ids)."""
    rng = np.random.default_rng(seed)
    keep = rng.random(len(tracks)) >= p_miss
    det = tracks.loc[keep, ["frame", "x", "y"]].copy()
    det["true_id"] = tracks.loc[keep, "track"].to_numpy()
    if n_false:
        nf = int(tracks["frame"].max()) + 1
        fp = pd.DataFrame({"frame": rng.integers(0, nf, n_false), "x": rng.uniform(box[0], box[2], n_false),
                           "y": rng.uniform(box[1], box[3], n_false), "true_id": -1 - np.arange(n_false)})
        det = pd.concat([det, fp], ignore_index=True)
    return det.sort_values("frame").reset_index(drop=True)
