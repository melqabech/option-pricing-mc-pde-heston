"""Monte-Carlo sous Black-Scholes et sous Heston.

- options européennes : estimateur simple, variables antithétiques, variable de
  contrôle (S_T actualisé), combinaison des deux, quasi-Monte-Carlo (Sobol brouillé) ;
- Greeks : dérivée trajectorielle (pathwise), rapport de vraisemblance (LR) et
  différences finies à nombres aléatoires communs ;
- options à barrière : surveillance discrète, avec ou sans correction par pont
  brownien (probabilité de franchissement entre deux dates) ;
- Heston : schéma QE d'Andersen (2008) pour la variance, discrétisation centrale du
  log-prix.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm, qmc


@dataclass
class MCResult:
    price: float
    stderr: float
    seconds: float
    n: int

    def ci(self, z=1.96):
        return self.price - z * self.stderr, self.price + z * self.stderr


def _terminal(S0, T, r, q, sigma, z):
    return S0 * np.exp((r - q - 0.5 * sigma**2) * T + sigma * np.sqrt(T) * z)


def _payoff(ST, K, kind):
    return np.maximum(ST - K, 0.0) if kind == "call" else np.maximum(K - ST, 0.0)


def european(S0, K, T, r, q, sigma, n, method="plain", kind="call", rng=None, n_scramble=16):
    """Prix d'un call/put européen par Monte-Carlo.

    method : plain | antithetic | control | antithetic+control | qmc
    Pour 'qmc', n points de Sobol brouillés sont répétés n_scramble fois (n/n_scramble
    points chacun) afin d'obtenir une erreur-type honnête.
    """
    rng = np.random.default_rng(rng)
    t0 = time.perf_counter()
    disc = np.exp(-r * T)
    if method == "qmc":
        m = max(int(round(np.log2(n / n_scramble))), 1)
        ests = []
        for _ in range(n_scramble):
            u = qmc.Sobol(d=1, scramble=True, seed=rng).random_base2(m)[:, 0]
            z = norm.ppf(np.clip(u, 1e-16, 1 - 1e-16))
            ests.append(disc * _payoff(_terminal(S0, T, r, q, sigma, z), K, kind).mean())
        ests = np.asarray(ests)
        return MCResult(ests.mean(), ests.std(ddof=1) / np.sqrt(n_scramble),
                        time.perf_counter() - t0, n_scramble * 2**m)

    anti = "antithetic" in method
    m = n // 2 if anti else n
    z = rng.standard_normal(m)
    ST = _terminal(S0, T, r, q, sigma, z)
    Y = disc * _payoff(ST, K, kind)
    X = disc * ST                                   # contrôle : E[X] = S0 e^{-qT}
    if anti:
        ST2 = _terminal(S0, T, r, q, sigma, -z)
        Y = 0.5 * (Y + disc * _payoff(ST2, K, kind))
        X = 0.5 * (X + disc * ST2)
    if "control" in method:
        c = np.cov(Y, X)
        beta = c[0, 1] / c[1, 1]
        Y = Y - beta * (X - S0 * np.exp(-q * T))
    return MCResult(Y.mean(), Y.std(ddof=1) / np.sqrt(len(Y)), time.perf_counter() - t0, n)


def greeks_european(S0, K, T, r, q, sigma, n, rng=None, bump=0.01):
    """Delta, gamma et vega d'un call européen par trois familles d'estimateurs.

    Renvoie {estimateur: {greek: (valeur, erreur-type)}}.
    """
    rng = np.random.default_rng(rng)
    z = rng.standard_normal(n)
    sq = np.sqrt(T)
    disc = np.exp(-r * T)
    ST = _terminal(S0, T, r, q, sigma, z)
    pay = disc * np.maximum(ST - K, 0.0)
    itm = (ST > K).astype(float)

    def m_se(x):
        return float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))

    out = {}
    # trajectorielle : dérivée du payoff le long de la trajectoire
    d_pw = disc * itm * ST / S0
    v_pw = disc * itm * ST * (np.log(ST / S0) - (r - q + 0.5 * sigma**2) * T) / sigma
    out["pathwise"] = {"delta": m_se(d_pw), "vega": m_se(v_pw)}
    # rapport de vraisemblance : dérivée de la densité
    d_lr = pay * z / (S0 * sigma * sq)
    g_lr = pay * ((z**2 - 1) / (S0**2 * sigma**2 * T) - z / (S0**2 * sigma * sq))
    v_lr = pay * ((z**2 - 1) / sigma - z * sq)
    out["likelihood_ratio"] = {"delta": m_se(d_lr), "gamma": m_se(g_lr), "vega": m_se(v_lr)}
    # mixte : LR appliqué au delta trajectoriel (gamma sans payoff discontinu)
    g_mix = disc * itm * ST / S0 * (z / (S0 * sigma * sq)) - d_pw / S0
    out["pathwise_lr"] = {"gamma": m_se(g_mix)}
    # différences finies centrées, nombres aléatoires communs
    h = bump * S0
    up = disc * np.maximum(ST * (S0 + h) / S0 - K, 0.0)
    dn = disc * np.maximum(ST * (S0 - h) / S0 - K, 0.0)
    out["finite_diff_crn"] = {"delta": m_se((up - dn) / (2 * h)),
                              "gamma": m_se((up - 2 * pay + dn) / h**2)}
    hs = 0.01 * sigma
    vu = disc * np.maximum(_terminal(S0, T, r, q, sigma + hs, z) - K, 0.0)
    vd = disc * np.maximum(_terminal(S0, T, r, q, sigma - hs, z) - K, 0.0)
    out["finite_diff_crn"]["vega"] = m_se((vu - vd) / (2 * hs))
    return out


def barrier_call(S0, K, H, T, r, q, sigma, n_paths, n_steps, direction="down",
                 bridge=False, rng=None, chunk=50_000, control=False):
    """Call knock-out (down-and-out ou up-and-out) par simulation exacte du log-prix
    sur une grille de n_steps dates de surveillance.

    bridge=False : surveillance discrète aux seules dates de la grille.
    bridge=True  : approximation de la surveillance continue ; on multiplie par la
    probabilité que le pont brownien ne touche pas H entre deux dates :
        P(pas de franchissement) = 1 - exp(-2 ln(H/S_i) ln(H/S_{i+1}) / (sigma^2 dt)).
    control=True : le call vanille des mêmes trajectoires (prix Black-Scholes connu)
    sert de variable de contrôle, coefficient optimal estimé.
    """
    rng = np.random.default_rng(rng)
    t0 = time.perf_counter()
    dt = T / n_steps
    mu = (r - q - 0.5 * sigma**2) * dt
    sd = sigma * np.sqrt(dt)
    lh = np.log(H)
    vals = []
    left = n_paths
    while left > 0:
        m = min(chunk, left)
        left -= m
        x = np.full(m, np.log(S0))
        alive = np.ones(m)
        for _ in range(n_steps):
            x_new = x + mu + sd * rng.standard_normal(m)
            if direction == "down":
                alive *= x_new > lh
            else:
                alive *= x_new < lh
            if bridge:
                a, b = x - lh, x_new - lh
                p_cross = np.exp(-2.0 * np.maximum(a * b, 0.0) / sd**2)
                alive *= 1.0 - p_cross
            x = x_new
        van = np.exp(-r * T) * np.maximum(np.exp(x) - K, 0.0)
        vals.append(np.stack([alive * van, van]))
    v, van = np.concatenate(vals, axis=1)
    if control:
        from .black_scholes import price as bs_price
        c = np.cov(v, van)
        v = v - c[0, 1] / c[1, 1] * (van - bs_price(S0, K, T, r, q, sigma))
    return MCResult(v.mean(), v.std(ddof=1) / np.sqrt(len(v)), time.perf_counter() - t0, n_paths)


# --------------------------------------------------------------------------
# Heston : schéma Quadratic-Exponential (Andersen, 2008)
# --------------------------------------------------------------------------
def heston_paths_step(x, v, dt, r, q, kappa, theta, sigma, rho, rng, psi_c=1.5):
    """Un pas du schéma QE pour (log S, v). Renvoie (x', v')."""
    m = v.shape[0]
    e = np.exp(-kappa * dt)
    mean = theta + (v - theta) * e
    s2 = v * sigma**2 * e / kappa * (1 - e) + theta * sigma**2 / (2 * kappa) * (1 - e) ** 2
    psi = s2 / np.maximum(mean**2, 1e-300)
    v_new = np.empty(m)
    quad = psi <= psi_c
    # régime quadratique : v' = a (b + Z)^2
    pq = psi[quad]
    b2 = 2 / pq - 1 + np.sqrt(2 / pq) * np.sqrt(2 / pq - 1)
    a = mean[quad] / (1 + b2)
    v_new[quad] = a * (np.sqrt(b2) + rng.standard_normal(quad.sum())) ** 2
    # régime exponentiel : masse en 0 + loi exponentielle
    ex = ~quad
    pe = (psi[ex] - 1) / (psi[ex] + 1)
    beta = (1 - pe) / mean[ex]
    u = rng.random(ex.sum())
    v_new[ex] = np.where(u <= pe, 0.0, np.log((1 - pe) / np.maximum(1 - u, 1e-300)) / beta)
    # log-prix, discrétisation centrale (gamma1 = gamma2 = 1/2)
    g1 = g2 = 0.5
    k0 = -rho * kappa * theta * dt / sigma
    k1 = g1 * dt * (kappa * rho / sigma - 0.5) - rho / sigma
    k2 = g2 * dt * (kappa * rho / sigma - 0.5) + rho / sigma
    k3 = g1 * dt * (1 - rho**2)
    k4 = g2 * dt * (1 - rho**2)
    x_new = (x + (r - q) * dt + k0 + k1 * v + k2 * v_new
             + np.sqrt(np.maximum(k3 * v + k4 * v_new, 0.0)) * rng.standard_normal(m))
    return x_new, v_new


def heston_mc(S0, T, r, q, params, payoffs, n_paths, n_steps, rng=None, chunk=50_000,
              barrier=None):
    """Monte-Carlo Heston. `payoffs` : dict nom -> fonction(S_T) ; `barrier` :
    dict nom -> (H, 'down'|'up', K) pour des calls knock-out surveillés à chaque pas
    (pont brownien appliqué avec la variance locale moyenne du pas).
    Renvoie {nom: MCResult}."""
    rng = np.random.default_rng(rng)
    t0 = time.perf_counter()
    v0, kappa, theta, sigma, rho = (params[k] for k in ("v0", "kappa", "theta", "sigma", "rho"))
    dt = T / n_steps
    disc = np.exp(-r * T)
    barrier = barrier or {}
    acc = {k: [] for k in list(payoffs) + list(barrier)}
    left = n_paths
    while left > 0:
        m = min(chunk, left)
        left -= m
        x = np.full(m, np.log(S0))
        v = np.full(m, v0)
        alive = {k: np.ones(m) for k in barrier}
        for _ in range(n_steps):
            x_new, v_new = heston_paths_step(x, v, dt, r, q, kappa, theta, sigma, rho, rng)
            var_dt = np.maximum(0.5 * (v + v_new), 1e-12) * dt
            for k, (H, d, _) in barrier.items():
                lh = np.log(H)
                alive[k] *= (x_new > lh) if d == "down" else (x_new < lh)
                p = np.exp(-2.0 * np.maximum((x - lh) * (x_new - lh), 0.0) / var_dt)
                alive[k] *= 1.0 - p
            x, v = x_new, v_new
        ST = np.exp(x)
        for k, f in payoffs.items():
            acc[k].append(disc * f(ST))
        for k, (H, d, K) in barrier.items():
            acc[k].append(disc * alive[k] * np.maximum(ST - K, 0.0))
    sec = time.perf_counter() - t0
    out = {}
    for k, lst in acc.items():
        y = np.concatenate(lst)
        out[k] = MCResult(y.mean(), y.std(ddof=1) / np.sqrt(len(y)), sec, n_paths)
    return out
