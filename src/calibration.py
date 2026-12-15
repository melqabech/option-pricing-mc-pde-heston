"""Calibration du modèle de Heston sur une surface de volatilité implicite.

Critère : somme des carrés des écarts de volatilité implicite (modèle - marché), le
critère de Sepp (2003) et du test QuantLib. Chaque évaluation calcule les prix
Heston (Gauss-Legendre, vectorisé par maturité) puis les inverse en volatilité par
Newton vectorisé démarré à la volatilité de marché. Optimisation : moindres carrés
bornés (scipy.optimize.least_squares, région de confiance), départs multiples.
"""
from __future__ import annotations

import time

import numpy as np
from scipy.optimize import least_squares
from scipy.stats import norm

from . import heston
from .data_loading import Surface

LOWER = np.array([1e-4, 1e-3, 1e-4, 1e-3, -0.999])
UPPER = np.array([2.0, 20.0, 2.0, 5.0, 0.999])


def to_dict(x):
    return dict(zip(heston.PARAM_NAMES, map(float, x)))


def model_prices(surface: Surface, params) -> np.ndarray:
    df = surface.quotes
    out = np.empty(len(df))
    for (T, r, q), g in df.groupby(["T", "r", "q"]):
        c = heston.call_price(surface.spot, g.K.values, T, r, q, params)
        p = c - surface.spot * np.exp(-q * T) + g.K.values * np.exp(-r * T)
        out[g.index] = np.where(g.kind.values == "call", c, p)
    return out


def implied_vols_newton(surface: Surface, prices, n_iter=8):
    """Inversion vectorisée ; démarre à la vol de marché (proche de la solution)."""
    df = surface.quotes
    S, K, T, r, q = surface.spot, df.K.values, df["T"].values, df.r.values, df.q.values
    is_call = df.kind.values == "call"
    s = df.iv.values.copy()
    sq = np.sqrt(T)
    for _ in range(n_iter):
        d1 = (np.log(S / K) + (r - q + 0.5 * s**2) * T) / (s * sq)
        d2 = d1 - s * sq
        call = S * np.exp(-q * T) * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        put = call - S * np.exp(-q * T) + K * np.exp(-r * T)
        f = np.where(is_call, call, put) - prices
        vega = S * np.exp(-q * T) * norm.pdf(d1) * sq
        s = np.clip(s - f / np.maximum(vega, 1e-8), 1e-3, 3.0)
    return s


def residuals(x, surface: Surface):
    p = model_prices(surface, to_dict(x))
    return implied_vols_newton(surface, p) - surface.quotes.iv.values


def calibrate(surface: Surface, starts, max_nfev=400):
    """Calibre depuis plusieurs points de départ ; renvoie le meilleur résultat."""
    best, history = None, []
    t0 = time.perf_counter()
    for x0 in starts:
        x0 = np.clip(np.asarray(x0, float), LOWER + 1e-6, UPPER - 1e-6)
        res = least_squares(residuals, x0, bounds=(LOWER, UPPER), args=(surface,),
                            method="trf", x_scale="jac", max_nfev=max_nfev,
                            ftol=1e-12, xtol=1e-12, gtol=1e-12)
        sse = float(np.sum((100 * res.fun) ** 2))
        history.append({"start": to_dict(x0), "params": to_dict(res.x), "sse_volpts2": sse,
                        "nfev": int(res.nfev)})
        if best is None or sse < best[1]:
            best = (res, sse)
    res, sse = best
    params = to_dict(res.x)
    iv_err = res.fun
    return {
        "params": params,
        "sse_volpts2": sse,
        "rmse_volpts": float(100 * np.sqrt(np.mean(iv_err**2))),
        "max_abs_err_volpts": float(100 * np.max(np.abs(iv_err))),
        "feller": heston.feller(params),
        "n_quotes": int(len(iv_err)),
        "iv_model": (surface.quotes.iv.values + iv_err).tolist(),
        "starts": history,
        "seconds": time.perf_counter() - t0,
    }


def default_starts(rng=0, n_random=4):
    rng = np.random.default_rng(rng)
    starts = [[0.1, 1.0, 0.1, 0.5, -0.5], [0.04, 2.0, 0.04, 0.3, -0.7]]
    for _ in range(n_random):
        starts.append([rng.uniform(0.01, 0.2), rng.uniform(0.5, 5), rng.uniform(0.01, 0.2),
                       rng.uniform(0.1, 1.5), rng.uniform(-0.9, 0.0)])
    return starts
