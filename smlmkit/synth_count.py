"""Synthetic counting data with ground truth: photobleaching traces of labelled oligomers and DNA-PAINT kinetics.

- `bleach_traces(n_traces, n_subunits, p_label, ...)`  intensity traces of spots that each hold `n_subunits` sites,
                                                      every site fluorescent with probability p_label; each dye
                                                      bleaches at an exponential time. Spots with no dye are not
                                                      seen by a microscope, so they are excluded (zero truncation).
- `paint_clusters(n_sites, ...)`                      DNA-PAINT localisations of origami-like groups of docking
                                                      sites with exponential bright / dark times
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def bleach_traces(n_traces=200, n_subunits=4, p_label=0.7, n_frames=400, unit=100.0, noise=20.0, bg=50.0,
                  bleach_frames=60.0, blink_prob=0.0, seed=0):
    """Returns (traces (n, T) float, true number of dyes per trace, true bleach frames list).

    Each dye adds `unit` intensity until it bleaches. Gaussian noise `noise` (per frame) on a constant background.
    `blink_prob` = per-dye probability of one transient off period (makes realistic upward steps)."""
    rng = np.random.default_rng(seed)
    traces, n_dyes, steps = [], [], []
    while len(traces) < n_traces:
        k = rng.binomial(n_subunits, p_label)
        if k == 0:
            continue  # invisible spot: never picked
        tb = np.sort(rng.exponential(bleach_frames, k).astype(int) + 1)
        t = np.arange(n_frames)
        tr = np.full(n_frames, float(bg))
        for b in tb:
            alive = t < b
            if blink_prob and rng.random() < blink_prob and b > 10:
                s = rng.integers(1, b - 3)
                alive &= ~((t >= s) & (t < s + rng.integers(2, 6)))
            tr += unit * alive
        traces.append(tr + rng.normal(0, noise, n_frames))
        n_dyes.append(int(np.sum(tb < n_frames)))
        steps.append(tb[tb < n_frames])
    return np.array(traces), np.array(n_dyes), steps


def _site_events(n_frames, tau_dark, tau_bright, rng):
    """Alternating exponential dark / bright periods for one docking site; returns list of (start, end) frames."""
    ev, t = [], rng.exponential(tau_dark)
    while t < n_frames:
        d = max(1.0, rng.exponential(tau_bright))
        ev.append((int(t), int(min(t + d, n_frames))))
        t += d + rng.exponential(tau_dark)
    return ev


def paint_clusters(counts=(1, 2, 3, 4, 5, 6), per_count=12, n_frames=30000, tau_dark=2000.0, tau_bright=4.0,
                   site_spacing=12.0, precision=6.0, fov=8000.0, seed=0):
    """DNA-PAINT localisations for groups with known numbers of docking sites.

    `tau_dark` (frames) is the single-site mean dark time = 1 / (k_on c). Returns (locs DataFrame with frame, x, y,
    precision, group, site; truth DataFrame with group, n_sites, x, y)."""
    rng = np.random.default_rng(seed)
    groups = [c for c in counts for _ in range(per_count)]
    centres = []
    while len(centres) < len(groups):
        c = rng.uniform(400, fov - 400, 2)
        if all(np.hypot(*(c - d)) > 300 for d in centres):
            centres.append(c)
    rows, truth = [], []
    for g, (n, c) in enumerate(zip(groups, centres)):
        grid = np.array([(i, j) for i in range(3) for j in range(3)], float) - 1
        sites = c + site_spacing * grid[rng.choice(9, n, replace=False)]
        truth.append((g, n, c[0], c[1]))
        for s_id, s in enumerate(sites):
            for a, b in _site_events(n_frames, tau_dark, tau_bright, rng):
                for f in range(a, max(b, a + 1)):
                    p = s + rng.normal(0, precision, 2)
                    rows.append((f, p[0], p[1], precision, g, s_id))
    locs = pd.DataFrame(rows, columns=["frame", "x", "y", "precision", "group", "site"])
    return locs.sort_values("frame").reset_index(drop=True), pd.DataFrame(truth, columns=["group", "n_sites", "x", "y"])
