"""Différences finies pour l'EDP de Black-Scholes en log-prix x = ln S.

En temps restant tau = T - t, la valeur V(tau, x) vérifie
    V_tau = 1/2 sigma^2 V_xx + (r - q - 1/2 sigma^2) V_x - r V.
Schéma theta (theta = 1 : implicite, 1/2 : Crank-Nicolson), différences centrées en
espace, conditions de Dirichlet, démarrage de Rannacher (quatre demi-pas implicites
à la place des deux premiers pas de Crank-Nicolson) et lissage du payoff par moyenne
sur la maille autour du strike. Les barrières continues sont posées exactement sur
un bord de la grille.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded


@dataclass
class PDEResult:
    price: float
    delta: float
    gamma: float
    theta: float
    seconds: float
    S: np.ndarray = field(repr=False)
    V: np.ndarray = field(repr=False)
    gamma_grid: np.ndarray = field(repr=False)


def _cell_average_call(x, dx, K):
    """Moyenne de max(e^y - K, 0) sur [x - dx/2, x + dx/2] (payoff lissé)."""
    a, b = x - dx / 2, x + dx / 2
    lk = np.log(K)
    lo = np.maximum(a, lk)
    val = np.where(b > lk, (np.exp(b) - np.exp(lo)) - K * (b - lo), 0.0)
    return val / dx


def solve(S0, K, T, r, q, sigma, nx=400, nt=200, kind="call", barrier=None,
          scheme="rannacher", width=5.0, smooth=True):
    """Prix et Greeks d'un call européen ou knock-out.

    barrier : None, ('down', H) ou ('up', H) (surveillance continue, sans remise).
    scheme  : 'cn' (Crank-Nicolson pur), 'rannacher' ou 'implicit'.
    """
    if kind != "call":
        raise NotImplementedError("le projet traite les calls ; puts par parité")
    t0 = time.perf_counter()
    L = width * sigma * np.sqrt(T)
    x0 = np.log(S0)
    x_lo, x_hi = x0 - L, x0 + L
    if barrier is not None:
        d, H = barrier
        if d == "down":
            x_lo = np.log(H)
        else:
            x_hi = np.log(H)
    x = np.linspace(x_lo, x_hi, nx + 1)
    dx = x[1] - x[0]
    S = np.exp(x)

    V = _cell_average_call(x, dx, K) if smooth else np.maximum(S - K, 0.0)
    if barrier is not None:
        V[0 if barrier[0] == "down" else -1] = 0.0

    a = 0.5 * sigma**2 / dx**2
    b = (r - q - 0.5 * sigma**2) / (2 * dx)
    lower, diag, upper = a - b, -2 * a - r, a + b   # opérateur A appliqué à V

    def bc(tau):
        lo_val = 0.0
        hi_val = S[-1] * np.exp(-q * tau) - K * np.exp(-r * tau)
        if barrier is not None and barrier[0] == "up":
            hi_val = 0.0
        return lo_val, hi_val

    def step(V, dtau, th, tau_new):
        n_int = nx - 1
        # (I - th dtau A) V_new = (I + (1-th) dtau A) V_old
        rhs = V[1:-1] + (1 - th) * dtau * (lower * V[:-2] + diag * V[1:-1] + upper * V[2:])
        lo_new, hi_new = bc(tau_new)
        rhs[0] += th * dtau * lower * lo_new
        rhs[-1] += th * dtau * upper * hi_new
        ab = np.zeros((3, n_int))
        ab[0, 1:] = -th * dtau * upper
        ab[1, :] = 1 - th * dtau * diag
        ab[2, :-1] = -th * dtau * lower
        Vn = np.empty_like(V)
        Vn[1:-1] = solve_banded((1, 1), ab, rhs)
        Vn[0], Vn[-1] = lo_new, hi_new
        return Vn

    dtau = T / nt
    tau = 0.0
    if scheme == "rannacher":
        for _ in range(4):
            tau += dtau / 2
            V = step(V, dtau / 2, 1.0, tau)
        n_rest, th = nt - 2, 0.5
    else:
        n_rest, th = nt, (0.5 if scheme == "cn" else 1.0)
    for _ in range(n_rest):
        tau += dtau
        V = step(V, dtau, th, tau)

    Vx = np.gradient(V, dx)
    Vxx = np.zeros_like(V)
    Vxx[1:-1] = (V[2:] - 2 * V[1:-1] + V[:-2]) / dx**2
    Vxx[0], Vxx[-1] = Vxx[1], Vxx[-2]
    gamma_grid = (Vxx - Vx) / S**2
    theta_grid = -(0.5 * sigma**2 * Vxx + (r - q - 0.5 * sigma**2) * Vx - r * V)
    interp = lambda arr: float(CubicSpline(x, arr)(x0))
    return PDEResult(price=interp(V), delta=interp(Vx) / S0, gamma=interp(gamma_grid),
                     theta=interp(theta_grid), seconds=time.perf_counter() - t0,
                     S=S, V=V, gamma_grid=gamma_grid)
