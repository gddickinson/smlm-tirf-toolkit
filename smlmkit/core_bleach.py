"""Photobleaching step counting and binomial subunit analysis.

- `chung_kennedy(x, windows, M, p)`        nonlinear edge-preserving filter (Chung & Kennedy 1991): forward and
                                           backward running means, weighted by how well each predicts the data
- `find_steps(x, max_steps, penalty)`      Kalafut & Visscher (2008) step finder: greedily add the change point
                                           that most lowers the Schwarz information criterion; stop when none does
- `count_bleach_steps(trace, ...)`         filter + steps -> number of downward steps, step sizes, quality flags
- `fit_binomial(counts, n_max, ...)`       zero-truncated binomial (spots with no fluorescent dye are invisible)
                                           maximum likelihood for each subunit number n, with profile-likelihood
                                           confidence interval for the labelling probability p
"""
from __future__ import annotations

import numpy as np
from scipy.stats import binom, chi2


def chung_kennedy(x, windows=(4, 8, 16), M: int = 10, p: float = 20.0) -> np.ndarray:
    """Chung-Kennedy filter. For each window N, forward mean (past N points) and backward mean (next N points) are
    weighted by [sum of squared prediction errors over the previous M points]^-p, so the filter follows the side of
    an edge that the data agree with instead of blurring across it."""
    x = np.asarray(x, float)
    n = len(x)
    preds, errs = [], []
    cs = np.concatenate([[0.0], np.cumsum(x)])
    idx = np.arange(n)
    for N in windows:
        lo = np.maximum(idx - N, 0)
        f = np.where(idx > 0, (cs[idx] - cs[lo]) / np.maximum(idx - lo, 1), x[0])
        hi = np.minimum(idx + 1 + N, n)
        b = np.where(idx < n - 1, (cs[hi] - cs[idx + 1]) / np.maximum(hi - idx - 1, 1), x[-1])
        for pr in (f, b):
            e2 = (x - pr) ** 2
            ce = np.concatenate([[0.0], np.cumsum(e2)])
            if pr is f:
                lo_e = np.maximum(idx - M + 1, 0)
                err = ce[idx + 1] - ce[lo_e]
            else:
                hi_e = np.minimum(idx + M, n)
                err = ce[hi_e] - ce[idx]
            preds.append(pr)
            errs.append(err)
    P, E = np.array(preds), np.array(errs)
    E = E / (E.mean(axis=0, keepdims=True) + 1e-12)
    w = (E + 1e-12) ** (-p)
    w /= w.sum(axis=0, keepdims=True)
    return (w * P).sum(axis=0)


def _segments_sse(cs, cs2, a, b):
    n = b - a
    s = cs[b] - cs[a]
    return (cs2[b] - cs2[a]) - s * s / n


def find_steps(x, max_steps: int = 20, penalty: float = 1.0, min_len: int = 3, guide=None) -> list[int]:
    """Change points (indices where a new level starts). SIC = (k + 2) ln n + n ln(sse / n) with k = number of
    steps (Kalafut & Visscher 2008); `penalty` scales the (k + 2) ln n term (1 = the published criterion).

    `guide` (optional, e.g. a Chung-Kennedy filtered copy) is used only to choose WHERE the next step goes; the
    SIC is always evaluated on the raw data `x`, whose independent noise the criterion assumes."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 2 * min_len:
        return []
    cs = np.concatenate([[0.0], np.cumsum(x)])
    cs2 = np.concatenate([[0.0], np.cumsum(x * x)])
    g = x if guide is None else np.asarray(guide, float)
    gs = np.concatenate([[0.0], np.cumsum(g)])
    gs2 = np.concatenate([[0.0], np.cumsum(g * g)])
    cps = [0, n]
    sse_total = _segments_sse(cs, cs2, 0, n)

    def sic(k, sse):
        return penalty * (k + 2) * np.log(n) + n * np.log(max(sse, 1e-12) / n)
    best = sic(0, sse_total)
    for k in range(1, max_steps + 1):
        cand = None
        for a, b in zip(cps[:-1], cps[1:]):
            if b - a < 2 * min_len:
                continue
            m = np.arange(a + min_len, b - min_len + 1)
            ggain = _segments_sse(gs, gs2, a, b) - (_segments_sse(gs, gs2, a, m) + _segments_sse(gs, gs2, m, b))
            j = int(np.argmax(ggain))
            gain = _segments_sse(cs, cs2, a, b) - (_segments_sse(cs, cs2, a, m[j]) + _segments_sse(cs, cs2, m[j], b))
            if cand is None or gain > cand[0]:
                cand = (gain, int(m[j]))
        if cand is None:
            break
        new = sic(k, sse_total - cand[0])
        if new >= best:
            break
        best, sse_total = new, sse_total - cand[0]
        cps = sorted(cps + [cand[1]])
    return cps[1:-1]


def levels(x, cps):
    edges = [0] + list(cps) + [len(x)]
    return np.array([np.mean(x[a:b]) for a, b in zip(edges[:-1], edges[1:])])


def prune_steps(x, cps, unit: float, min_frac: float = 0.5) -> list[int]:
    """Repeatedly remove the change point with the smallest level difference while it is below min_frac x unit
    (a real bleaching step is one unit; smaller ones are noise or one step split in two)."""
    cps = list(cps)
    while cps:
        d = np.abs(np.diff(levels(x, cps)))
        j = int(np.argmin(d))
        if d[j] >= min_frac * unit:
            break
        cps.pop(j)
    return cps


def count_bleach_steps(trace, use_filter: bool = False, penalty: float = 2.0, min_len: int = 3,
                       max_steps: int = 20, unit: float | None = None, min_frac: float = 0.5) -> dict:
    """Steps of one trace. With `unit` (single-dye step size) small steps are pruned and each downward step counts
    as round(size / unit) dyes (>= 1), so two dyes bleaching in the same frame count as two.

    Returns n_down (steps), n_dyes (quantised count), n_up, sizes, change points, levels, fit, filtered, and
    `ok` = False when the trace has an upward step (blinking, a second spot drifting in) or no step at all."""
    x = np.asarray(trace, float)
    y = chung_kennedy(x)
    cps = find_steps(x, max_steps=max_steps, penalty=penalty, min_len=min_len, guide=y if use_filter else None)
    if unit:
        cps = prune_steps(x, cps, unit, min_frac)
    lv = levels(x, cps)
    d = np.diff(lv)
    sizes = -d[d < 0]
    n_dyes = int(np.sum(np.maximum(np.round(sizes / unit), 1))) if unit else int(len(sizes))
    fit = np.repeat(lv, np.diff([0] + list(cps) + [len(x)]))
    return {"n_down": int(len(sizes)), "n_dyes": n_dyes, "n_up": int((d > 0).sum()), "sizes": sizes, "cps": cps,
            "levels": lv, "fit": fit, "filtered": y, "ok": bool((d > 0).sum() == 0 and len(d) > 0)}


def analyse_traces(traces, penalty: float = 2.0, min_len: int = 3, use_filter: bool = False,
                   quantise: bool = True, min_frac: float = 0.5, unit: float | None = None):
    """Two passes over all traces: (1) raw step finding; the single-dye unit is the median size of the LAST step
    of each trace (the last dye to bleach is almost always alone); (2) prune and quantise with that unit.
    Returns (list of per-trace dicts, unit)."""
    first = [count_bleach_steps(t, use_filter, penalty, min_len) for t in traces]
    if unit is None:
        last = [r["sizes"][-1] for r in first if r["ok"] and len(r["sizes"])]
        unit = float(np.median(last)) if last else None
    if not quantise or not unit:
        return first, unit
    return [count_bleach_steps(t, use_filter, penalty, min_len, unit=unit, min_frac=min_frac)
            for t in traces], unit


def ztb_logpmf(k, n, p):
    """Zero-truncated binomial log pmf: P(k | k > 0) = C(n,k) p^k (1-p)^(n-k) / (1 - (1-p)^n), k = 1..n."""
    k = np.asarray(k)
    return binom.logpmf(k, n, p) - np.log1p(-(1 - p) ** n)


def _model_logpmf(k, n, p, eps, kmax, zero_truncated):
    """log P(k) = log[(1 - eps) Binom(k; n, p) (zero-truncated) + eps / kmax]: a small fraction eps of traces is
    miscounted (spurious or missed steps) and spread uniformly over 1..kmax, so one bad trace cannot force n up."""
    k = np.asarray(k)
    lb = ztb_logpmf(k, n, p) if zero_truncated else binom.logpmf(k, n, p)
    b = np.where(k <= n, np.exp(lb), 0.0)
    return np.log((1 - eps) * b + eps / kmax + 1e-300)


def fit_binomial(counts, n_max: int = 8, zero_truncated: bool = True, robust: bool = True) -> dict:
    """For each subunit number n = 1..n_max, maximum-likelihood labelling probability p (and miscount fraction eps
    when `robust`); the best n has the highest likelihood (all n have the same number of free parameters).

    Returns rows (n, p, eps, loglik, chi2, df, pvalue, expected), best n, p, eps, a 95 % profile-likelihood interval
    for p, and the observed histogram. n and p are partly confounded (the mean pins down roughly n p), so n is
    decided by the SHAPE of the histogram; with few traces neighbouring n fit almost equally well (see the table)."""
    from scipy.optimize import minimize
    counts = np.asarray(counts, int)
    counts = counts[counts > 0] if zero_truncated else counts
    if len(counts) < 5:
        raise ValueError("need at least 5 step counts")
    kmax = max(int(counts.max()), n_max)
    hist = np.bincount(counts, minlength=kmax + 1)
    ks_all = np.arange(1 if zero_truncated else 0, kmax + 1)
    obs_all = hist[ks_all]

    def nll(par, n):
        p, eps = (par[0], par[1]) if robust else (par[0], 0.0)
        return -(obs_all * _model_logpmf(ks_all, n, p, eps, kmax, zero_truncated)).sum()
    rows = []
    n_lo = 1 if robust else int(counts.max())
    for n in range(n_lo, n_max + 1):
        best = None
        for p0 in (0.3, 0.6, 0.9):
            x0 = [p0, 0.02] if robust else [p0]
            bnds = [(1e-4, 1 - 1e-4), (0.0, 0.3)] if robust else [(1e-4, 1 - 1e-4)]
            r = minimize(nll, x0, args=(n,), bounds=bnds, method="L-BFGS-B")
            if best is None or r.fun < best.fun:
                best = r
        p, eps = float(best.x[0]), float(best.x[1]) if robust else 0.0
        expct = len(counts) * np.exp(_model_logpmf(ks_all, n, p, eps, kmax, zero_truncated))
        ok = expct > 0.5
        c2 = float(((obs_all[ok] - expct[ok]) ** 2 / expct[ok]).sum())
        dof = max(int(ok.sum()) - (3 if robust else 2), 1)
        rows.append({"n": n, "p": p, "eps": eps, "loglik": -float(best.fun), "chi2": c2, "df": dof,
                     "pvalue": float(chi2.sf(c2, dof)), "expected": expct, "ks": ks_all})
    best = max(rows, key=lambda d: d["loglik"])
    grid = np.linspace(0.005, 0.995, 199)
    prof = np.array([-nll([p, best["eps"]], best["n"]) for p in grid]) if robust else \
        np.array([-nll([p], best["n"]) for p in grid])
    inside = grid[prof >= best["loglik"] - 0.5 * chi2.ppf(0.95, 1)]
    ci = (float(inside.min()), float(inside.max())) if len(inside) else (np.nan, np.nan)
    return {"rows": rows, "n": best["n"], "p": best["p"], "eps": best["eps"], "p_ci": ci, "hist": hist,
            "n_traces": len(counts)}
