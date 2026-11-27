"""Hidden Markov model of diffusive states from step lengths (positions um, time s).

Each step of a track is emitted by one of K hidden states with diffusion coefficient D_k. For a 2-D step of length r
the density is Rayleigh: p(r | k) = r / v_k exp(-r^2 / (2 v_k)), with per-axis variance v_k = 2 D_k dt + 2 sigma^2
(sigma = localisation error). States switch between consecutive steps with transition matrix P.

- `fit_hmm(steps_list, K, dt, sigma)`   Baum-Welch (EM) with scaled forward-backward over all tracks; returns D, P,
                                        initial probabilities, log-likelihood, BIC
- `viterbi(r, model)`                   most likely state path of one track
- `steps_by_track(df)`                  list of step-length arrays (consecutive frames only)

Ignoring the correlation that localisation error induces between consecutive steps is an approximation; it is
small when sigma^2 << D dt. vbSPT (Persson et al. 2013) uses a variational Bayes version of the same model.
"""
from __future__ import annotations

import numpy as np


def steps_by_track(df) -> list[np.ndarray]:
    out = []
    for _, g in df.sort_values(["track", "frame"]).groupby("track"):
        f = g["frame"].to_numpy()
        xy = g[["x", "y"]].to_numpy(float)
        ok = np.diff(f) == 1
        r = np.hypot(*np.diff(xy, axis=0).T)
        if ok.all():
            if len(r):
                out.append(r)
        else:  # split at gaps so every step spans exactly one frame
            cut = np.nonzero(~ok)[0]
            for i, piece in enumerate(np.split(r, cut)):
                piece = piece[1:] if i else piece  # drop the step that spans the gap
                if len(piece):
                    out.append(piece)
    return [o for o in out if len(o)]


def _emis(r, v):
    return r[:, None] / v[None] * np.exp(-r[:, None] ** 2 / (2 * v[None])) + 1e-300


def _fwd_bwd(e, mask, P, pi):
    """Scaled forward-backward for a batch: e (B, T, K) emissions (1 where padded), mask (B, T) valid steps.
    Returns gamma (B, T, K) (zero where padded), summed xi (K, K) and the total log-likelihood."""
    B, T, K = e.shape
    a = np.zeros((B, T, K))
    c = np.ones((B, T))
    a[:, 0] = pi[None] * e[:, 0]
    c[:, 0] = a[:, 0].sum(axis=1)
    a[:, 0] /= c[:, 0, None]
    for t in range(1, T):
        a[:, t] = (a[:, t - 1] @ P) * e[:, t]
        c[:, t] = a[:, t].sum(axis=1)
        a[:, t] /= c[:, t, None]
    b = np.ones((B, T, K))
    xi = np.zeros((K, K))
    for t in range(T - 2, -1, -1):
        eb = e[:, t + 1] * b[:, t + 1]
        b[:, t] = (eb @ P.T) / c[:, t + 1, None]
        w = mask[:, t + 1] / c[:, t + 1]
        xi += np.einsum("bi,ij,bj->ij", a[:, t] * w[:, None], P, eb)
    gamma = a * b * mask[:, :, None]
    return gamma, xi, float(np.log(c).sum())


def _batch(steps_list):
    T = max(len(s) for s in steps_list)
    R = np.zeros((len(steps_list), T))
    M = np.zeros((len(steps_list), T))
    for i, s in enumerate(steps_list):
        R[i, :len(s)] = s
        M[i, :len(s)] = 1.0
    return R, M


def fit_hmm(steps_list, K: int = 2, dt: float = 0.02, sigma: float = 0.0, iters: int = 200, tol: float = 1e-7):
    """Baum-Welch on all tracks jointly. Returns dict with D (ascending, um^2/s), P (per-frame transitions),
    pi, loglik, bic, n_steps, occupancy (fraction of steps per state)."""
    steps_list = [np.asarray(s, float) for s in steps_list if len(s)]
    allr = np.concatenate(steps_list) if steps_list else np.zeros(0)
    if len(allr) < 20 * K:
        raise ValueError(f"need at least {20 * K} steps for {K} states")
    R, M = _batch(steps_list)
    v = np.mean(allr ** 2) / 2 * np.geomspace(0.15, 2.0, K) if K > 1 else np.array([np.mean(allr ** 2) / 2])
    P = np.full((K, K), 0.1 / max(K - 1, 1))
    np.fill_diagonal(P, 0.9 if K > 1 else 1.0)
    pi = np.full(K, 1 / K)
    ll_old = -np.inf
    for _ in range(iters):
        e = np.where(M[:, :, None] > 0, _emis(R.ravel(), v).reshape(R.shape + (K,)), 1.0)
        g, xi, ll = _fwd_bwd(e, M, P, pi)
        den_v = g.sum(axis=(0, 1))
        v = np.maximum((g * R[:, :, None] ** 2).sum(axis=(0, 1)) / (2 * np.maximum(den_v, 1e-300)), 1e-12)
        P = xi / np.maximum(xi.sum(axis=1, keepdims=True), 1e-300)
        pi = g[:, 0].sum(axis=0) / g[:, 0].sum()
        if abs(ll - ll_old) < tol * abs(ll):
            break
        ll_old = ll
    order = np.argsort(v)
    v, P, pi, occ = v[order], P[np.ix_(order, order)], pi[order], (den_v / den_v.sum())[order]
    n_par = K + K * (K - 1) + (K - 1)
    D = (v - 2 * sigma ** 2) / (2 * dt)
    return {"D": D, "v": v, "P": P, "pi": pi, "loglik": ll, "bic": n_par * np.log(len(allr)) - 2 * ll,
            "n_steps": len(allr), "occupancy": occ, "K": K, "dt": dt}


def viterbi(r, model) -> np.ndarray:
    r = np.asarray(r, float)
    le = np.log(_emis(r, model["v"]))
    lP = np.log(model["P"] + 1e-300)
    T, K = le.shape
    d = np.log(model["pi"] + 1e-300) + le[0]
    back = np.zeros((T, K), int)
    for t in range(1, T):
        s = d[:, None] + lP
        back[t] = np.argmax(s, axis=0)
        d = s[back[t], np.arange(K)] + le[t]
    path = np.zeros(T, int)
    path[-1] = int(np.argmax(d))
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def dwell_times(P, dt):
    """Mean dwell time (s) in each state from the per-frame self-transition probability: dt / (1 - P_kk)."""
    return dt / np.maximum(1 - np.diag(P), 1e-12)
