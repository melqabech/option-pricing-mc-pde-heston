"""Formules fermées de Black-Scholes-Merton : prix, Greeks, volatilité implicite,
options à barrière continûment surveillées (Reiner-Rubinstein) et correction de
surveillance discrète de Broadie-Glasserman-Kou.

Toutes les fonctions acceptent des tableaux numpy (diffusion des dimensions).
Convention : S spot, K strike, T maturité (années), r taux sans risque,
q taux de dividende continu, sigma volatilité.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

N = norm.cdf
n = norm.pdf


def d1_d2(S, K, T, r, q, sigma):
    sig_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / sig_t
    return d1, d1 - sig_t


def price(S, K, T, r, q, sigma, kind="call"):
    """Prix d'un call ou d'un put européen."""
    d1, d2 = d1_d2(S, K, T, r, q, sigma)
    df_q, df_r = np.exp(-q * T), np.exp(-r * T)
    if kind == "call":
        return S * df_q * N(d1) - K * df_r * N(d2)
    if kind == "put":
        return K * df_r * N(-d2) - S * df_q * N(-d1)
    raise ValueError(kind)


def greeks(S, K, T, r, q, sigma, kind="call"):
    """Delta, gamma, vega, theta (par an) et rho analytiques."""
    d1, d2 = d1_d2(S, K, T, r, q, sigma)
    df_q, df_r = np.exp(-q * T), np.exp(-r * T)
    sq = np.sqrt(T)
    gamma = df_q * n(d1) / (S * sigma * sq)
    vega = S * df_q * n(d1) * sq
    common = -S * df_q * n(d1) * sigma / (2 * sq)
    if kind == "call":
        delta = df_q * N(d1)
        theta = common - r * K * df_r * N(d2) + q * S * df_q * N(d1)
        rho = K * T * df_r * N(d2)
    else:
        delta = -df_q * N(-d1)
        theta = common + r * K * df_r * N(-d2) - q * S * df_q * N(-d1)
        rho = -K * T * df_r * N(-d2)
    return {"delta": delta, "gamma": gamma, "vega": vega, "theta": theta, "rho": rho}


def implied_vol(target, S, K, T, r, q, kind="call", lo=1e-4, hi=5.0):
    """Volatilité implicite par Newton protégé, repli sur Brent (vectorisé)."""
    target, S, K, T = np.broadcast_arrays(*(np.asarray(x, float) for x in (target, S, K, T)))
    r = np.broadcast_to(np.asarray(r, float), target.shape)
    q = np.broadcast_to(np.asarray(q, float), target.shape)
    out = np.full(target.shape, np.nan)
    for idx in np.ndindex(target.shape):
        args = (S[idx], K[idx], T[idx], r[idx], q[idx])
        f = lambda s: price(*args, s, kind) - target[idx]
        if f(lo) * f(hi) > 0:
            continue                      # prix hors des bornes d'arbitrage
        s = 0.25
        for _ in range(30):               # Newton
            v = greeks(*args, s, kind)["vega"]
            fs = f(s)
            if abs(fs) < 1e-12:
                break
            step = fs / v if v > 1e-10 else np.inf
            s_new = s - step
            if not (lo < s_new < hi) or not np.isfinite(s_new):
                s = brentq(f, lo, hi, xtol=1e-12)
                break
            s = s_new
        out[idx] = s
    return out if out.shape else float(out)


# --------------------------------------------------------------------------
# Options à barrière (calls knock-out, sans remise), surveillance continue
# --------------------------------------------------------------------------
def _barrier_terms(S, K, H, T, r, q, sigma):
    sq = sigma * np.sqrt(T)
    lam = (r - q + 0.5 * sigma**2) / sigma**2
    x1 = np.log(S / H) / sq + lam * sq
    y = np.log(H**2 / (S * K)) / sq + lam * sq
    y1 = np.log(H / S) / sq + lam * sq
    return sq, lam, x1, y, y1


def down_and_out_call(S, K, H, T, r, q, sigma):
    """Call down-and-out (Hull, ch. 26) ; vaut 0 si S <= H."""
    sq, lam, x1, y, y1 = _barrier_terms(S, K, H, T, r, q, sigma)
    dq, dr = S * np.exp(-q * T), K * np.exp(-r * T)
    p = (H / S) ** (2 * lam)
    if H <= K:
        c_di = dq * p * N(y) - dr * p * (S / H) ** 2 * N(y - sq)
        val = price(S, K, T, r, q, sigma, "call") - c_di
    else:
        val = (dq * N(x1) - dr * N(x1 - sq)
               - dq * p * N(y1) + dr * p * (S / H) ** 2 * N(y1 - sq))
    return np.where(S > H, val, 0.0)


def up_and_out_call(S, K, H, T, r, q, sigma):
    """Call up-and-out avec H > K (Hull, ch. 26) ; vaut 0 si S >= H."""
    if H <= K:
        return np.zeros_like(np.asarray(S, float))
    sq, lam, x1, y, y1 = _barrier_terms(S, K, H, T, r, q, sigma)
    dq, dr = S * np.exp(-q * T), K * np.exp(-r * T)
    p = (H / S) ** (2 * lam)
    c_ui = (dq * N(x1) - dr * N(x1 - sq)
            - dq * p * (N(-y) - N(-y1))
            + dr * p * (S / H) ** 2 * (N(-y + sq) - N(-y1 + sq)))
    val = price(S, K, T, r, q, sigma, "call") - c_ui
    return np.where(S < H, val, 0.0)


BGK_BETA = 0.5826  # -zeta(1/2)/sqrt(2*pi)


def bgk_shift(H, sigma, dt, direction):
    """Barrière continue équivalente à une surveillance discrète de pas dt
    (Broadie, Glasserman et Kou, 1997) : on éloigne la barrière du spot."""
    sgn = 1.0 if direction == "up" else -1.0
    return H * np.exp(sgn * BGK_BETA * sigma * np.sqrt(dt))
