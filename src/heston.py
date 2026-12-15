"""Modèle de Heston (1993) : fonction caractéristique et prix semi-fermés.

    dS = (r - q) S dt + sqrt(v) S dW1
    dv = kappa (theta - v) dt + sigma sqrt(v) dW2,   d<W1, W2> = rho dt

Fonction caractéristique de X_T = ln(S_T / F_T) sous la forme « little trap »
d'Albrecher et al. (2007), numériquement stable pour les maturités longues.
Prix d'un call par la formule de Lewis (2000) :
    C = e^{-rT} [ F - sqrt(F K) / pi * int_0^inf Re( e^{i u k} phi(u - i/2) ) / (u^2 + 1/4) du ],
avec k = ln(F / K). Une quadrature de Gauss-Legendre fixe sert à la calibration
(vectorisée sur tous les strikes d'une maturité), scipy.quad sert de référence.
"""
from __future__ import annotations

import numpy as np
from scipy.integrate import quad

PARAM_NAMES = ("v0", "kappa", "theta", "sigma", "rho")


def charfn(u, T, v0, kappa, theta, sigma, rho):
    """phi(u) = E[exp(i u X_T)], X_T = ln(S_T / F_T). u peut être complexe."""
    u = np.asarray(u, dtype=complex)
    iu = 1j * u
    beta = kappa - rho * sigma * iu
    d = np.sqrt(beta**2 + sigma**2 * (iu + u**2))
    g = (beta - d) / (beta + d)
    e = np.exp(-d * T)
    C = kappa * theta / sigma**2 * ((beta - d) * T - 2.0 * np.log((1 - g * e) / (1 - g)))
    D = (beta - d) / sigma**2 * (1 - e) / (1 - g * e)
    return np.exp(C + D * v0)


_GL_X, _GL_W = np.polynomial.legendre.leggauss(256)


def call_price(S0, K, T, r, q, params, u_max=250.0):
    """Prix de calls de même maturité T pour un vecteur de strikes K (Gauss-Legendre)."""
    K = np.atleast_1d(np.asarray(K, float))
    F = S0 * np.exp((r - q) * T)
    u = 0.5 * u_max * (_GL_X + 1.0)
    w = 0.5 * u_max * _GL_W
    phi = charfn(u - 0.5j, T, *(params[k] for k in PARAM_NAMES))
    k = np.log(F / K)[:, None]
    integrand = np.real(np.exp(1j * u[None, :] * k) * phi[None, :]) / (u**2 + 0.25)
    integral = integrand @ w
    return np.exp(-r * T) * (F - np.sqrt(F * K) / np.pi * integral)


def call_price_quad(S0, K, T, r, q, params):
    """Prix de référence (intégration adaptative), un seul strike."""
    F = S0 * np.exp((r - q) * T)
    k = np.log(F / K)
    p = tuple(params[n] for n in PARAM_NAMES)
    f = lambda u: np.real(np.exp(1j * u * k) * charfn(u - 0.5j, T, *p)) / (u**2 + 0.25)
    integral, _ = quad(f, 0.0, np.inf, limit=500, epsabs=1e-12, epsrel=1e-10)
    return np.exp(-r * T) * (F - np.sqrt(F * K) / np.pi * integral)


def put_price(S0, K, T, r, q, params, **kw):
    """Put par parité call-put."""
    K = np.atleast_1d(np.asarray(K, float))
    return call_price(S0, K, T, r, q, params, **kw) - S0 * np.exp(-q * T) + K * np.exp(-r * T)


def feller(params) -> float:
    """2 kappa theta - sigma^2 (> 0 : la variance n'atteint pas 0)."""
    return 2 * params["kappa"] * params["theta"] - params["sigma"] ** 2
