"""Pixel-integrated Gaussian PSF model, batch fitting (least squares and Poisson MLE) and precision bounds.

All fitting works on a batch of K square regions of interest (ROIs, shape K x W x W) in **photons** and is vectorised
over spots, so thousands of spots fit in well under a second.

- `psf_model(theta, W, astig)`       expected photons per pixel and its derivatives (Jacobian)
- `fit_rois(rois, method, ...)`       Levenberg-Marquardt fit: "lsq" (unweighted least squares) or "mle" (Poisson
                                      likelihood, optional sCMOS read-noise shift of Huang et al. 2013)
- `fisher_crlb(theta, W, ...)`        Cramer-Rao lower bound from the Fisher information of the pixelated model
- `thompson_sd`, `mortensen_lsq_sd`, `mortensen_mle_sd`   analytic precision formulas (nm or px; same unit as inputs)

Parameter order: x, y (px, ROI coordinates, pixel centres at 0..W-1), N (total photons), b (background photons per
pixel), s (Gaussian sigma, px) -- or, with `astig=True`, sx and sy (separate widths for astigmatic 3-D).
"""
from __future__ import annotations

import numpy as np
from scipy.special import erf

SQ2 = np.sqrt(2.0)
SQ2PI = np.sqrt(2.0 * np.pi)


def _axis(c, s, coords):
    """Integrated 1-D Gaussian over unit pixels, with derivatives wrt centre and width. c, s: (K,1); coords (W,)."""
    lo = coords[None, :] - c - 0.5
    hi = coords[None, :] - c + 0.5
    e = 0.5 * (erf(hi / (SQ2 * s)) - erf(lo / (SQ2 * s)))
    glo = np.exp(-lo ** 2 / (2 * s ** 2))
    ghi = np.exp(-hi ** 2 / (2 * s ** 2))
    de_dc = (glo - ghi) / (SQ2PI * s)
    de_ds = (lo * glo - hi * ghi) / (SQ2PI * s ** 2)
    return e, de_dc, de_ds


def psf_model(theta: np.ndarray, W: int, astig: bool = False):
    """Expected photons mu (K, W*W) and Jacobian J (K, P, W*W) for parameters theta (K, P).

    P = 5 (x, y, N, b, s) or 6 with astig (x, y, N, b, sx, sy).
    """
    theta = np.atleast_2d(theta)
    coords = np.arange(W, dtype=float)
    x, y, n, b = (theta[:, i:i + 1] for i in range(4))
    sx = theta[:, 4:5]
    sy = theta[:, 5:6] if astig else sx
    ex, dex_dx, dex_ds = _axis(x, sx, coords)
    ey, dey_dy, dey_ds = _axis(y, sy, coords)
    # pixel (row=y, col=x) flattened row-major
    exy = ey[:, :, None] * ex[:, None, :]
    K = theta.shape[0]
    mu = (b[:, :, None] + n[:, :, None] * exy).reshape(K, -1)
    jac = [
        (n[:, :, None] * ey[:, :, None] * dex_dx[:, None, :]).reshape(K, -1),
        (n[:, :, None] * dey_dy[:, :, None] * ex[:, None, :]).reshape(K, -1),
        exy.reshape(K, -1),
        np.ones_like(mu),
    ]
    if astig:
        jac.append((n[:, :, None] * ey[:, :, None] * dex_ds[:, None, :]).reshape(K, -1))
        jac.append((n[:, :, None] * dey_ds[:, :, None] * ex[:, None, :]).reshape(K, -1))
    else:
        jac.append((n[:, :, None] * (dey_ds[:, :, None] * ex[:, None, :]
                                     + ey[:, :, None] * dex_ds[:, None, :])).reshape(K, -1))
    return mu, np.stack(jac, axis=1)


def initial_guess(rois: np.ndarray, sigma: float, astig: bool = False) -> np.ndarray:
    """Background = median of the ROI border; photons = background-subtracted sum; centre = weighted centroid."""
    K, W, _ = rois.shape
    border = np.concatenate([rois[:, 0, :], rois[:, -1, :], rois[:, 1:-1, 0], rois[:, 1:-1, -1]], axis=1)
    b = np.maximum(np.median(border, axis=1), 0.1)
    sig = np.clip(rois - b[:, None, None], 0, None)
    tot = sig.sum(axis=(1, 2)) + 1e-9
    c = np.arange(W)
    x = (sig.sum(axis=1) * c).sum(axis=1) / tot
    y = (sig.sum(axis=2) * c).sum(axis=1) / tot
    cols = [x, y, np.maximum(tot, 1.0), b, np.full(K, sigma)]
    if astig:
        cols.append(np.full(K, sigma))
    return np.column_stack(cols)


def _cost(rois_flat, mu, method, rv):
    if method == "mle":
        m = np.maximum(mu + rv, 1e-9)
        d = np.maximum(rois_flat + rv, 0)
        return (m - d * np.log(m)).sum(axis=1)
    return ((rois_flat - mu) ** 2).sum(axis=1)


def _clamp(theta, W, fit_sigma, sigma0):
    theta[:, 0:2] = np.clip(theta[:, 0:2], -1.0, W)
    theta[:, 2] = np.maximum(theta[:, 2], 1.0)
    theta[:, 3] = np.maximum(theta[:, 3], 1e-3)
    if fit_sigma:
        theta[:, 4:] = np.clip(theta[:, 4:], 0.4, W / 2.0)
    else:
        theta[:, 4:] = sigma0
    return theta


def fit_rois(rois: np.ndarray, method: str = "mle", sigma: float = 1.3, fit_sigma: bool = True,
             astig: bool = False, readnoise: float = 0.0, iters: int = 40) -> dict:
    """Fit a Gaussian PSF to each ROI (photons). Returns dict of arrays: x, y, N, b, s (or sx, sy), crlb_x, crlb_y,
    converged, cost. `readnoise` (photo-electrons RMS) shifts data and model by readnoise^2 (Huang et al. 2013)."""
    rois = np.asarray(rois, float)
    if rois.ndim != 3 or rois.shape[0] == 0:
        return _empty(astig)
    if method not in ("mle", "lsq"):
        raise ValueError("method must be 'mle' or 'lsq'")
    K, W, _ = rois.shape
    flat = rois.reshape(K, -1)
    rv = readnoise ** 2
    theta = initial_guess(rois, sigma, astig)
    mu, J = psf_model(theta, W, astig)
    cost = _cost(flat, mu, method, rv)
    lam = np.full(K, 1e-2)
    P = theta.shape[1]
    active = np.ones(P, bool)
    if not fit_sigma:
        active[4:] = False
    for _ in range(iters):
        if method == "mle":
            m = np.maximum(mu + rv, 1e-9)
            g = np.einsum("kpn,kn->kp", J, (flat + rv) / m - 1.0)
            H = np.einsum("kpn,kqn,kn->kpq", J, J, 1.0 / m)
        else:
            g = np.einsum("kpn,kn->kp", J, flat - mu)
            H = np.einsum("kpn,kqn->kpq", J, J)
        H = H[:, active][:, :, active]
        g = g[:, active]
        diag = np.einsum("kii->ki", H)
        A = H + (lam[:, None] * (diag + 1e-9))[:, :, None] * np.eye(active.sum())[None]
        try:
            step = np.linalg.solve(A, g[..., None])[..., 0]
        except np.linalg.LinAlgError:
            break
        step[:, :2] = np.clip(step[:, :2], -1.0, 1.0)
        trial = theta.copy()
        trial[:, active] += step
        trial = _clamp(trial, W, fit_sigma, sigma)
        mu_t, J_t = psf_model(trial, W, astig)
        cost_t = _cost(flat, mu_t, method, rv)
        better = cost_t < cost
        theta[better], mu[better], J[better], cost[better] = trial[better], mu_t[better], J_t[better], cost_t[better]
        lam = np.where(better, lam * 0.3, lam * 10.0)
        lam = np.clip(lam, 1e-6, 1e6)
        if np.all(np.abs(step[:, :2]).max(axis=1) < 1e-4):
            break
    crlb = fisher_crlb(theta, W, astig=astig, readnoise=readnoise, fit_sigma=fit_sigma)
    out = {"x": theta[:, 0], "y": theta[:, 1], "N": theta[:, 2], "b": theta[:, 3]}
    if astig:
        out["sx"], out["sy"] = theta[:, 4], theta[:, 5]
    else:
        out["s"] = theta[:, 4]
    out.update(crlb_x=crlb[:, 0], crlb_y=crlb[:, 1], cost=cost,
               converged=(theta[:, 0] > 0) & (theta[:, 0] < W - 1) & (theta[:, 1] > 0) & (theta[:, 1] < W - 1))
    return out


def _empty(astig):
    keys = ["x", "y", "N", "b"] + (["sx", "sy"] if astig else ["s"]) + ["crlb_x", "crlb_y", "cost", "converged"]
    return {k: np.zeros(0) for k in keys}


def fisher_crlb(theta: np.ndarray, W: int, astig: bool = False, readnoise: float = 0.0,
                fit_sigma: bool = True, excess: float = 1.0) -> np.ndarray:
    """Cramer-Rao lower bound (standard deviations, same units as theta) for each parameter, shape (K, P).

    Fisher information for Poisson pixels: I_ij = sum_k (dmu_k/dtheta_i)(dmu_k/dtheta_j) / (mu_k + readnoise^2).
    `excess` (EMCCD excess-noise factor F^2 = 2) scales the variance. Parameters not fitted are excluded."""
    theta = np.atleast_2d(np.asarray(theta, float))
    mu, J = psf_model(theta, W, astig)
    P = theta.shape[1]
    active = np.ones(P, bool)
    if not fit_sigma:
        active[4:] = False
    info = np.einsum("kpn,kqn,kn->kpq", J, J, 1.0 / np.maximum(mu + readnoise ** 2, 1e-9))
    info = info[:, active][:, :, active] + 1e-12 * np.eye(active.sum())[None]
    cov = np.linalg.inv(info)
    sd = np.full((theta.shape[0], P), np.nan)
    sd[:, active] = np.sqrt(np.clip(np.einsum("kii->ki", cov), 0, None) * excess)
    return sd


def crlb_xy(n_photons, bg, sigma_px, W: int = 11, readnoise: float = 0.0, fit_sigma: bool = True,
            excess: float = 1.0) -> np.ndarray:
    """CRLB on x (px) for a spot at the ROI centre, for each photon count in `n_photons` (array)."""
    n = np.atleast_1d(np.asarray(n_photons, float))
    c = (W - 1) / 2.0
    theta = np.column_stack([np.full_like(n, c), np.full_like(n, c), n, np.full_like(n, bg),
                             np.full_like(n, sigma_px)])
    return fisher_crlb(theta, W, readnoise=readnoise, fit_sigma=fit_sigma, excess=excess)[:, 0]


def thompson_sd(n, b, s, a):
    """Thompson, Larson & Webb (2002): var = (s^2 + a^2/12)/N + 8 pi s^4 b^2 / (a^2 N^2).
    s: PSF sigma, a: pixel size (same length unit), b: background SD per pixel (photons), N: photons."""
    n = np.asarray(n, float)
    return np.sqrt((s ** 2 + a ** 2 / 12) / n + 8 * np.pi * s ** 4 * b ** 2 / (a ** 2 * n ** 2))


def mortensen_lsq_sd(n, b, s, a, excess=1.0):
    """Mortensen et al. (2010) least-squares precision: var = F sa^2/N (16/9 + 8 pi sa^2 b / (N a^2)),
    sa^2 = s^2 + a^2/12, b = background photons per pixel (expected count, not SD), F = excess-noise factor."""
    n = np.asarray(n, float)
    sa2 = s ** 2 + a ** 2 / 12
    return np.sqrt(excess * sa2 / n * (16 / 9 + 8 * np.pi * sa2 * b / (n * a ** 2)))


def mortensen_mle_sd(n, b, s, a, excess=1.0):
    """Mortensen et al. (2010) maximum-likelihood precision: var = F sa^2/N [1 + int_0^1 ln t / (1 + t/tau) dt]^-1,
    tau = 2 pi sa^2 b / (N a^2). Equals sa^2/N without background."""
    n = np.atleast_1d(np.asarray(n, float))
    sa2 = s ** 2 + a ** 2 / 12
    t = np.linspace(1e-6, 1, 4001)
    out = []
    for ni in n:
        tau = 2 * np.pi * sa2 * b / (ni * a ** 2)
        integ = 0.0 if tau <= 0 else np.trapezoid(np.log(t) / (1 + t / tau), t)
        out.append(excess * sa2 / ni / max(1 + integ, 1e-12))
    return np.sqrt(np.array(out))


def sigma_from_optics(wavelength_nm: float, na: float) -> float:
    """Gaussian approximation of the in-focus Airy disc: sigma ~ 0.21 lambda / NA
    (Zhang, Zerubia & Olivo-Marin 2007)."""
    return 0.21 * wavelength_nm / na
