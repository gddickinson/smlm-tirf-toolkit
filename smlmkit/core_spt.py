"""Single-particle-tracking analysis: MSD, jump distances and moment scaling spectrum (positions um, time s).

- `track_arrays(df)`                    {track id: (frames, xy)} from a table with track, frame, x, y
- `msd_track(frames, xy, max_lag)`      time-averaged MSD per lag (missing frames handled) and pair counts
- `ensemble_msd(tracks, max_lag)`       pair-weighted mean MSD over tracks, with standard error
- `fit_msd_linear(t, msd, ...)`         MSD = 4 D t + 4 sigma^2 - (4/3) D t_exp  (Michalet 2010)
- `fit_msd_anomalous(t, msd)`           MSD = 4 D_alpha t^alpha + c
- `fit_msd_confined(t, msd)`            MSD = R^2 (1 - exp(-4 D t / R^2)) + c  (reflecting disc of radius R)
- `jump_lengths(tracks, lag)`           step lengths at a given lag
- `fit_jumps(r, n_pop, t, sigma)`       maximum-likelihood mixture of 1-3 diffusing populations (EM), BIC
- `mss_slope(frames, xy)`               moment scaling spectrum slope (Ewers et al. 2005)
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit


def track_arrays(df) -> dict:
    out = {}
    for k, g in df.sort_values(["track", "frame"]).groupby("track"):
        out[k] = (g["frame"].to_numpy().astype(int), g[["x", "y"]].to_numpy(float))
    return out


def _dense(frames, xy):
    f0 = frames.min()
    p = np.full((frames.max() - f0 + 1, 2), np.nan)
    p[frames - f0] = xy
    return p


def msd_track(frames, xy, max_lag: int, power: float = 2.0):
    """Mean |displacement|^power per lag 1..max_lag (NaN where no pairs) and number of pairs per lag."""
    p = _dense(np.asarray(frames), np.asarray(xy))
    out, cnt = np.full(max_lag, np.nan), np.zeros(max_lag, int)
    for lag in range(1, min(max_lag, len(p) - 1) + 1):
        d = p[lag:] - p[:-lag]
        r = np.hypot(d[:, 0], d[:, 1])
        r = r[np.isfinite(r)]
        if len(r):
            out[lag - 1] = np.mean(r ** power)
            cnt[lag - 1] = len(r)
    return out, cnt


def ensemble_msd(tracks: dict, max_lag: int):
    """Pair-weighted ensemble MSD, its standard error across tracks, and total pairs per lag."""
    vals, cnts = [], []
    for frames, xy in tracks.values():
        m, c = msd_track(frames, xy, max_lag)
        vals.append(np.nan_to_num(m))
        cnts.append(c)
    vals, cnts = np.array(vals), np.array(cnts)
    tot = cnts.sum(axis=0)
    mean = (vals * cnts).sum(axis=0) / np.maximum(tot, 1)
    has = cnts > 0
    sd = np.array([np.std(vals[has[:, j], j]) / np.sqrt(max(has[:, j].sum(), 1)) for j in range(max_lag)])
    mean[tot == 0] = np.nan
    return mean, sd, tot


def fit_msd_linear(t, msd, n_points: int = 4, t_exp: float = 0.0, w=None) -> dict:
    """Weighted linear fit of the first n_points: MSD = 4 D t + c. Localisation error from the offset:
    sigma^2 = (c + (4/3) D t_exp) / 4 (continuous exposure t_exp; Michalet 2010). sigma is NaN if negative."""
    t, msd = np.asarray(t[:n_points], float), np.asarray(msd[:n_points], float)
    ok = np.isfinite(msd)
    if ok.sum() < 2:
        return {"D": np.nan, "offset": np.nan, "sigma": np.nan}
    wt = None if w is None else np.sqrt(np.asarray(w[:n_points], float)[ok])
    slope, c = np.polyfit(t[ok], msd[ok], 1, w=wt)
    D = slope / 4
    s2 = (c + 4 / 3 * D * t_exp) / 4
    return {"D": D, "offset": c, "sigma": np.sqrt(s2) if s2 > 0 else np.nan}


def fit_msd_anomalous(t, msd, n_points: int | None = None, offset: float | None = None) -> dict:
    """MSD = 4 D_alpha t^alpha + c (c fitted unless `offset` is given, e.g. 4 sigma^2 from a linear fit)."""
    n = n_points or len(t)
    t, msd = np.asarray(t[:n], float), np.asarray(msd[:n], float)
    ok = np.isfinite(msd) & (msd > 0)
    t, msd = t[ok], msd[ok]
    if len(t) < 3:
        return {"D_alpha": np.nan, "alpha": np.nan, "offset": np.nan}
    if offset is None:
        def f(tt, d, a, c):
            return 4 * d * tt ** a + c
        p0 = [msd[0] / (4 * t[0]), 1.0, 0.0]
        lo, hi = [1e-9, 0.05, -abs(msd[0])], [1e3, 2.0, msd[0]]
    else:
        def f(tt, d, a):
            return 4 * d * tt ** a + offset
        p0, lo, hi = [msd[0] / (4 * t[0]), 1.0], [1e-9, 0.05], [1e3, 2.0]
    try:
        popt, _ = curve_fit(f, t, msd, p0=p0, bounds=(lo, hi), sigma=msd, maxfev=20000)
    except (RuntimeError, ValueError):
        return {"D_alpha": np.nan, "alpha": np.nan, "offset": np.nan}
    return {"D_alpha": popt[0], "alpha": popt[1], "offset": popt[2] if offset is None else offset}


def fit_msd_confined(t, msd, n_points: int | None = None) -> dict:
    """MSD = R^2 (1 - exp(-4 D t / R^2)) + c. Plateau R^2 for a reflecting disc of radius R (uniform occupancy)."""
    n = n_points or len(t)
    t, msd = np.asarray(t[:n], float), np.asarray(msd[:n], float)
    ok = np.isfinite(msd)
    t, msd = t[ok], msd[ok]
    if len(t) < 4:
        return {"R": np.nan, "D": np.nan, "offset": np.nan}

    def f(tt, r, d, c):
        return r ** 2 * (1 - np.exp(-4 * d * tt / r ** 2)) + c
    top = max(msd.max(), 1e-6)
    try:
        popt, _ = curve_fit(f, t, msd, p0=[np.sqrt(top), (msd[1] - msd[0]) / (4 * (t[1] - t[0])) + 1e-6, 0.0],
                            bounds=([1e-4, 1e-7, -top], [10 * np.sqrt(top) + 1, 1e3, top]), maxfev=20000)
    except (RuntimeError, ValueError):
        return {"R": np.nan, "D": np.nan, "offset": np.nan}
    return {"R": popt[0], "D": popt[1], "offset": popt[2]}


def jump_lengths(tracks: dict, lag: int = 1) -> np.ndarray:
    out = []
    for frames, xy in tracks.values():
        p = _dense(frames, xy)
        d = p[lag:] - p[:-lag]
        r = np.hypot(d[:, 0], d[:, 1])
        out.append(r[np.isfinite(r)])
    return np.concatenate(out) if out else np.zeros(0)


def jump_pdf(r, frac, s):
    """Mixture of 2-D displacement-length densities: sum f_i r / (2 s_i) exp(-r^2 / (4 s_i)), s_i = D_i t + sigma^2."""
    r = np.asarray(r, float)[:, None]
    return (np.asarray(frac)[None] * r / (2 * np.asarray(s)[None]) * np.exp(-r ** 2 / (4 * np.asarray(s)[None])))


def fit_jumps(r, n_pop: int = 2, t: float = 0.02, sigma: float = 0.0, iters: int = 500, seed: int = 0) -> dict:
    """EM maximum-likelihood fit. Returns D (um^2/s, sorted ascending), fractions, loglik, BIC.
    D_i = (s_i - sigma^2) / t, where sigma is the localisation error (um); sigma = 0 gives apparent D."""
    r = np.asarray(r, float)
    r = r[np.isfinite(r) & (r > 0)]
    if len(r) < 10 * n_pop:
        raise ValueError(f"need at least {10 * n_pop} jumps for {n_pop} population(s)")
    msq = np.mean(r ** 2) / 4
    s = msq * np.geomspace(0.2, 2.0, n_pop) if n_pop > 1 else np.array([msq])
    f = np.full(n_pop, 1 / n_pop)
    ll_old = -np.inf
    for _ in range(iters):
        p = jump_pdf(r, f, s) + 1e-300
        tot = p.sum(axis=1, keepdims=True)
        w = p / tot
        f = w.mean(axis=0)
        s = np.maximum((w * r[:, None] ** 2).sum(axis=0) / (4 * w.sum(axis=0) + 1e-300), 1e-12)
        ll = np.log(tot).sum()
        if ll - ll_old < 1e-8 * abs(ll):
            break
        ll_old = ll
    order = np.argsort(s)
    s, f = s[order], f[order]
    k = 2 * n_pop - 1
    return {"D": (s - sigma ** 2) / t, "frac": f, "s": s, "loglik": ll, "bic": k * np.log(len(r)) - 2 * ll,
            "n": len(r)}


def mss_slope(frames, xy, max_lag: int | None = None, orders=(1, 2, 3, 4, 5, 6)):
    """Moment scaling spectrum slope: gamma_nu = d log mu_nu / d log lag for moments nu, then the slope of
    gamma_nu vs nu. 0.5 = free diffusion, < 0.5 sub-diffusive / confined, > 0.5 directed (Ewers et al. 2005)."""
    n = len(frames)
    max_lag = max_lag or max(3, n // 3)
    lags = np.arange(1, max_lag + 1)
    gam = []
    for nu in orders:
        m, _ = msd_track(frames, xy, max_lag, power=nu)
        ok = np.isfinite(m) & (m > 0)
        if ok.sum() < 3:
            return np.nan
        gam.append(np.polyfit(np.log(lags[ok]), np.log(m[ok]), 1)[0])
    nus = np.array((0,) + tuple(orders), float)
    return float(np.polyfit(nus, np.r_[0.0, gam], 1)[0])
