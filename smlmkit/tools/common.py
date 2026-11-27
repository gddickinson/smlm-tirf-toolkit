"""Helpers shared by the tool modules: unpack demo vs uploaded input, render localisations for display, and build
plot series (histograms, CDFs) for Result.plot()."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..core_render import render_gauss, render_hist


def unpack(data, key: str):
    """(input, truth dict): the demo passes {key: input, ...truth}, an upload passes the input alone."""
    if isinstance(data, dict):
        return data[key], data
    return data, {}


def need_cols(df: pd.DataFrame, cols, what="table"):
    miss = [c for c in cols if c not in df.columns]
    if miss:
        raise ValueError(f"{what} needs column(s) {miss}; found {list(df.columns)}")
    if len(df) == 0:
        raise ValueError(f"{what} is empty")


def locs_image(df: pd.DataFrame, max_side: int = 512, px: float | None = None, box=None, sigma: float | None = None):
    """Gaussian rendering of localisations sized to <= max_side pixels. Returns (image, px, box)."""
    x0, y0 = (df["x"].min(), df["y"].min()) if box is None else box[:2]
    x1, y1 = (df["x"].max(), df["y"].max()) if box is None else box[2:]
    box = (x0, y0, x1, y1)
    side = max(x1 - x0, y1 - y0, 1.0)
    px = px or max(side / max_side, 1.0)
    if sigma is not None or "precision" in df:
        s = sigma if sigma is not None else df["precision"].to_numpy()
        img = render_gauss(df["x"], df["y"], s, px, box, min_sigma=px / 2)
    else:
        img = render_hist(df["x"], df["y"], px, box)
    return img, px, box


def to_px(df, px, box):
    """Localisation coordinates (nm) -> display pixel coordinates of an image rendered with (px, box)."""
    return (df["x"].to_numpy() - box[0]) / px - 0.5, (df["y"].to_numpy() - box[1]) / px - 0.5


def hist_series(values, bins=30, name="data", rng=None, density=False, color=None):
    v = np.asarray(values, float)
    v = v[np.isfinite(v)]
    h, e = np.histogram(v, bins=bins, range=rng, density=density)
    s = {"name": name, "x": 0.5 * (e[1:] + e[:-1]), "y": h, "kind": "bar"}
    if color:
        s["color"] = color
    return s, e


def line(x, y, name, color=None, dash=False, kind="line"):
    s = {"name": name, "x": np.asarray(x), "y": np.asarray(y), "kind": kind}
    if color:
        s["color"] = color
    if dash:
        s["dash"] = True
    return s


def subsample(df: pd.DataFrame, n: int, seed: int = 0) -> pd.DataFrame:
    return df if len(df) <= n else df.sample(n, random_state=seed).sort_index()


def draw_tracks(df: pd.DataFrame, value_col: str | None = None, size: int = 480, box=None):
    """Rasterise tracks (track, frame, x, y) as 1-px lines into an integer label image (0 = background).
    Pixel value = track index + 1, or `value_col` + 1 per segment (e.g. a state or class). Returns (img, scale, box)."""
    from skimage.draw import line as draw_line
    box = box or (df["x"].min(), df["y"].min(), df["x"].max(), df["y"].max())
    span = max(box[2] - box[0], box[3] - box[1], 1e-9)
    scale = (size - 1) / span
    img = np.zeros((int((box[3] - box[1]) * scale) + 1, int((box[2] - box[0]) * scale) + 1), int)
    for k, (_, g) in enumerate(df.sort_values(["track", "frame"]).groupby("track")):
        c = ((g["x"].to_numpy() - box[0]) * scale).astype(int)
        r = ((g["y"].to_numpy() - box[1]) * scale).astype(int)
        vals = (g[value_col].to_numpy().astype(int) + 1) if value_col else np.full(len(g), k + 1)
        for i in range(len(g) - 1):
            rr, cc = draw_line(r[i], c[i], r[i + 1], c[i + 1])
            ok = (rr >= 0) & (rr < img.shape[0]) & (cc >= 0) & (cc < img.shape[1])
            img[rr[ok], cc[ok]] = vals[i + 1]
    return img, scale, box
