"""Linking detections through time with linear assignment (Hungarian algorithm), as in Jaqaman et al. (2008).

- `link_frames(frames, xy, max_dist, memory)`   one pass through time: each frame's detections are assigned to the
                                                open tracks (last seen <= memory+1 frames ago) by a global LAP on
                                                squared distance / elapsed frames, gated at max_dist * sqrt(gap)
- `close_gaps(frames, xy, ids, max_dist, max_gap)`  second LAP between track ends and later track starts
- `link_tracks(...)`                            step 1 (memory 0) + step 2 (gap closing): the two-step scheme
- `link_scores(pred_ids, true_ids, frames)`     link precision / recall against ground-truth identities

The LAP uses Jaqaman's augmented cost matrix: every row/column can also take a "no link" alternative whose cost is
just above the gate, so links are made only when cheaper than starting/ending a track.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import cKDTree

BIG = 1e12


def _lap(cost: np.ndarray, alt: float) -> list[tuple[int, int]]:
    """Solve the augmented LAP for a (n, m) cost matrix (BIG = forbidden); returns accepted (row, col) links."""
    n, m = cost.shape
    if n == 0 or m == 0:
        return []
    aug = np.full((n + m, m + n), BIG)
    aug[:n, :m] = cost
    aug[:n, m:] = np.where(np.eye(n, dtype=bool), alt, BIG)
    aug[n:, :m] = np.where(np.eye(m, dtype=bool), alt, BIG)
    lower = np.where(cost.T < BIG, cost.T.min() if np.isfinite(cost.T.min()) else 0.0, BIG)
    aug[n:, m:] = lower
    r, c = linear_sum_assignment(aug)
    return [(i, j) for i, j in zip(r, c) if i < n and j < m and cost[i, j] < BIG]


def link_frames(frames, xy, max_dist: float, memory: int = 0) -> np.ndarray:
    """Track id for every detection. frames (n,), xy (n, 2). `memory` = frames a track may be missing."""
    frames = np.asarray(frames, int)
    xy = np.asarray(xy, float).reshape(-1, 2)
    ids = np.full(len(frames), -1)
    if len(frames) == 0:
        return ids
    order = np.argsort(frames, kind="stable")
    uniq = np.unique(frames)
    starts = np.searchsorted(frames[order], uniq)
    ends = np.r_[starts[1:], len(order)]
    last_pos, last_frame = np.zeros((0, 2)), np.zeros(0, int)
    track_of_slot = np.zeros(0, int)
    next_id = 0
    for f, a, b in zip(uniq, starts, ends):
        idx = order[a:b]
        cur = xy[idx]
        open_ = (f - last_frame) <= memory + 1
        slots = np.nonzero(open_)[0]
        links = []
        if len(slots) and len(cur):
            gap = (f - last_frame[slots]).astype(float)
            tree = cKDTree(cur)
            cost = np.full((len(slots), len(cur)), BIG)
            reach = max_dist * np.sqrt(gap.max())
            for k, nb in enumerate(tree.query_ball_point(last_pos[slots], reach)):
                for j in nb:
                    d2 = np.sum((last_pos[slots[k]] - cur[j]) ** 2)
                    if d2 <= max_dist ** 2 * gap[k]:
                        cost[k, j] = d2 / gap[k]
            links = _lap(cost, alt=1.05 * max_dist ** 2)
        linked = set()
        for k, j in links:
            s = slots[k]
            ids[idx[j]] = track_of_slot[s]
            last_pos[s], last_frame[s] = cur[j], f
            linked.add(j)
        new = [j for j in range(len(cur)) if j not in linked]
        if new:
            ids[idx[new]] = np.arange(next_id, next_id + len(new))
            last_pos = np.vstack([last_pos, cur[new]])
            last_frame = np.r_[last_frame, np.full(len(new), f)]
            track_of_slot = np.r_[track_of_slot, np.arange(next_id, next_id + len(new))]
            next_id += len(new)
        # forget tracks that can no longer be continued
        keep = (f - last_frame) <= memory + 1
        last_pos, last_frame, track_of_slot = last_pos[keep], last_frame[keep], track_of_slot[keep]
    return ids


def close_gaps(frames, xy, ids, max_dist: float, max_gap: int = 2, max_segments: int = 3000) -> np.ndarray:
    """Join track ends to later track starts (gap of 2..max_gap+1 frames) with one global LAP."""
    frames = np.asarray(frames, int)
    xy = np.asarray(xy, float)
    ids = np.asarray(ids).copy()
    if max_gap < 1 or len(ids) == 0:
        return ids
    tid = np.unique(ids)
    first = {t: None for t in tid}
    last = {t: None for t in tid}
    for i in np.argsort(frames, kind="stable"):
        t = ids[i]
        if first[t] is None:
            first[t] = i
        last[t] = i
    if len(tid) > max_segments:
        tid = tid[:max_segments]
    e_idx = np.array([last[t] for t in tid])
    s_idx = np.array([first[t] for t in tid])
    cost = np.full((len(tid), len(tid)), BIG)
    tree = cKDTree(xy[s_idx])
    for a, i in enumerate(e_idx):
        for b in tree.query_ball_point(xy[i], max_dist * np.sqrt(max_gap + 1)):
            g = frames[s_idx[b]] - frames[i]
            if 2 <= g <= max_gap + 1 and tid[a] != tid[b]:
                d2 = np.sum((xy[i] - xy[s_idx[b]]) ** 2)
                if d2 <= max_dist ** 2 * g:
                    cost[a, b] = d2 / g
    links = _lap(cost, alt=1.05 * max_dist ** 2)
    parent = {t: t for t in np.unique(ids)}

    def root(t):
        while parent[t] != t:
            t = parent[t]
        return t
    for a, b in links:
        parent[root(tid[b])] = root(tid[a])
    return np.array([root(t) for t in ids])


def link_tracks(frames, xy, max_dist: float, max_gap: int = 2) -> np.ndarray:
    """Two-step linking: frame-to-frame LAP, then gap-closing LAP. Returns consecutive track ids from 0."""
    ids = link_frames(frames, xy, max_dist, memory=0)
    ids = close_gaps(frames, xy, ids, max_dist, max_gap)
    _, ids = np.unique(ids, return_inverse=True)
    return ids


def link_scores(pred_ids, true_ids, frames) -> dict:
    """Compare consecutive links (detection -> next detection of the same track) with the truth.

    Precision = fraction of predicted links that join two detections of the same true particle consecutively;
    recall = fraction of true links recovered."""
    frames = np.asarray(frames)

    def links(ids):
        out = set()
        order = np.lexsort((frames, ids))
        for a, b in zip(order[:-1], order[1:]):
            if ids[a] == ids[b]:
                out.add((a, b))
        return out
    p, t = links(np.asarray(pred_ids)), links(np.asarray(true_ids))
    tp = len(p & t)
    return {"precision": tp / max(len(p), 1), "recall": tp / max(len(t), 1), "n_pred": len(p), "n_true": len(t)}


def merge_blinks(df, max_dist: float = 50.0, max_gap: int = 1):
    """Merge localisations of one blink (same molecule in consecutive frames, dark gaps <= max_gap frames) into a
    single localisation: photon-weighted mean position, summed photons, precision combined as 1/sqrt(sum 1/p^2).

    `df` needs frame, x, y (nm); photons and precision are used when present. Returns (merged DataFrame with
    n_frames, first_frame, last_frame; group id per input row)."""
    import pandas as pd
    if len(df) == 0:
        return df.assign(n_frames=[], first_frame=[], last_frame=[]), np.zeros(0, int)
    g = link_frames(df["frame"].to_numpy(), df[["x", "y"]].to_numpy(), max_dist, memory=max_gap)
    w = df["photons"].to_numpy(float) if "photons" in df else np.ones(len(df))
    tmp = pd.DataFrame({"g": g, "frame": df["frame"].to_numpy(), "w": w, "wx": w * df["x"].to_numpy(),
                        "wy": w * df["y"].to_numpy()})
    if "precision" in df:
        tmp["ip"] = 1.0 / np.maximum(df["precision"].to_numpy(float), 1e-6) ** 2
    agg = tmp.groupby("g").agg(frame=("frame", "min"), last_frame=("frame", "max"), n_frames=("frame", "size"),
                               w=("w", "sum"), wx=("wx", "sum"), wy=("wy", "sum"),
                               **({"ip": ("ip", "sum")} if "precision" in df else {}))
    out = pd.DataFrame({"frame": agg["frame"], "x": agg["wx"] / agg["w"], "y": agg["wy"] / agg["w"],
                        "n_frames": agg["n_frames"], "first_frame": agg["frame"], "last_frame": agg["last_frame"]})
    if "photons" in df:
        out["photons"] = agg["w"]
    if "precision" in df:
        out["precision"] = 1.0 / np.sqrt(agg["ip"])
    return out.reset_index(drop=True), g
