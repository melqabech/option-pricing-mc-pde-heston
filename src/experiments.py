"""Expériences du projet. Chaque fonction écrit ses figures / tables et renvoie un
dictionnaire de résultats (sérialisé dans reports/results.json par run_pipeline)."""
from __future__ import annotations

import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import black_scholes as bs
from . import calibration as cal
from . import config as C
from . import data_loading as dl
from . import finite_differences as fd
from . import heston
from . import monte_carlo as mc
from .plots import color, save, setup

setup()
B = C.BASE


def _slope(x, y):
    return float(np.polyfit(np.log(x), np.log(y), 1)[0])


# ---------------------------------------------------------------------------
# 1. Monte-Carlo : convergence et réduction de variance
# ---------------------------------------------------------------------------
METHODS = ["plain", "antithetic", "control", "antithetic+control", "qmc"]
METHOD_FR = {"plain": "MC simple", "antithetic": "antithétique", "control": "variable de contrôle",
             "antithetic+control": "antithétique + contrôle", "qmc": "QMC Sobol brouillé"}
MC_KEY = {"plain": "mc", "antithetic": "mc_anti", "control": "mc_cv",
          "antithetic+control": "mc_both", "qmc": "qmc"}


def mc_convergence():
    ref = float(bs.price(B["S0"], B["K"], B["T"], B["r"], B["q"], B["sigma"]))
    rng = np.random.default_rng(C.SEED)
    rows = []
    for meth in METHODS:
        for n in C.MC_SIZES:
            est, se, sec = [], [], []
            for _ in range(C.MC_REPS):
                res = mc.european(**B, n=n, method=meth, rng=rng)
                est.append(res.price); se.append(res.stderr); sec.append(res.seconds)
            est = np.array(est)
            rows.append({"method": meth, "n": n, "rmse": float(np.sqrt(np.mean((est - ref) ** 2))),
                         "bias": float(est.mean() - ref), "mean_stderr": float(np.mean(se)),
                         "coverage95": float(np.mean(np.abs(est - ref) <= 1.96 * np.array(se))),
                         "seconds": float(np.mean(sec))})
    df = pd.DataFrame(rows)
    base = df[df.method == "plain"].set_index("n")
    df["var_reduction"] = [base.loc[n, "rmse"] ** 2 / r for n, r in zip(df.n, df.rmse ** 2)]
    df["efficiency_gain"] = [(base.loc[n, "rmse"] ** 2 * base.loc[n, "seconds"]) / (r**2 * s)
                             for n, r, s in zip(df.n, df.rmse, df.seconds)]
    df.to_csv(C.TAB_DIR / "mc_convergence.csv", index=False)

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    for meth in METHODS:
        d = df[df.method == meth]
        ax.loglog(d.n, d.rmse, "o-", color=color(MC_KEY[meth]), label=METHOD_FR[meth], ms=4)
    n0 = np.array(C.MC_SIZES, float)
    r0 = df[(df.method == "plain")].rmse.values[0]
    ax.loglog(n0, r0 * (n0 / n0[0]) ** -0.5, ":", color=C.TEXT_2, lw=1, label=r"pente $-1/2$")
    ax.set_xlabel("nombre de trajectoires N"); ax.set_ylabel("RMSE vs Black-Scholes")
    ax.set_title("Monte-Carlo : convergence et réduction de variance")
    ax.legend(fontsize=8)
    save(fig, "01_mc_convergence")

    big = df[df.n == max(C.MC_SIZES)].set_index("method")
    return {
        "reference_price": ref,
        "slopes": {m: _slope(df[df.method == m].n, df[df.method == m].rmse) for m in METHODS},
        "at_max_n": {m: {k: float(big.loc[m, k]) for k in
                         ("rmse", "mean_stderr", "coverage95", "seconds", "var_reduction",
                          "efficiency_gain")} for m in METHODS},
        "n_max": max(C.MC_SIZES), "reps": C.MC_REPS,
    }


# ---------------------------------------------------------------------------
# 2. Différences finies : convergence et schémas
# ---------------------------------------------------------------------------
def pde_convergence():
    ref = bs.price(B["S0"], B["K"], B["T"], B["r"], B["q"], B["sigma"])
    gref = bs.greeks(B["S0"], B["K"], B["T"], B["r"], B["q"], B["sigma"])
    rows = []
    for nx, nt in C.PDE_GRIDS:
        best = None
        for _ in range(3):                       # chronométrage : meilleur de 3
            r = fd.solve(**B, nx=nx, nt=nt)
            best = r if best is None or r.seconds < best.seconds else best
        rows.append({"nx": nx, "nt": nt, "price": best.price,
                     "err_price": abs(best.price - ref), "err_delta": abs(best.delta - gref["delta"]),
                     "err_gamma": abs(best.gamma - gref["gamma"]),
                     "err_theta": abs(best.theta - gref["theta"]), "seconds": best.seconds})
    df = pd.DataFrame(rows)
    df.to_csv(C.TAB_DIR / "pde_convergence.csv", index=False)
    order = {k: float(np.mean(np.log2(df[k].values[:-1] / df[k].values[1:])))
             for k in ("err_price", "err_delta", "err_gamma")}

    # schémas en temps : grands pas de temps, payoff non lissé, maturité 3 mois
    p = dict(B, T=0.25)
    gp = bs.greeks(p["S0"], p["K"], p["T"], p["r"], p["q"], p["sigma"])
    schemes = {}
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for sch, lab in (("cn", "Crank-Nicolson"), ("rannacher", "Crank-Nicolson + Rannacher"),
                     ("implicit", "Euler implicite")):
        r = fd.solve(**p, nx=400, nt=10, scheme=sch, smooth=False)
        m = (r.S > 85) & (r.S < 115)
        ax.plot(r.S[m], r.gamma_grid[m], color=color({"cn": "cn", "rannacher": "rannacher",
                                                      "implicit": "implicit"}[sch]), label=lab, lw=1.6)
        errs = []
        for nt in (10, 20, 40, 80, 160):
            errs.append(abs(fd.solve(**p, nx=1600, nt=nt, scheme=sch, smooth=False).price
                            - bs.price(p["S0"], p["K"], p["T"], p["r"], p["q"], p["sigma"])))
        schemes[sch] = {"gamma_err_atm": float(abs(r.gamma - gp["gamma"])),
                        "time_errors": errs, "time_order": float(np.mean(np.log2(np.array(errs[:-1]) / errs[1:])))}
    S_ = np.linspace(85, 115, 300)
    ax.plot(S_, bs.greeks(S_, p["K"], p["T"], p["r"], p["q"], p["sigma"])["gamma"], ":",
            color=C.TEXT, lw=1.2, label="exact")
    ax.set_ylim(-0.02, 0.12)
    ax.set_xlabel("spot S"); ax.set_ylabel(r"$\Gamma$")
    ax.set_title("Gamma : oscillations de Crank-Nicolson (10 pas, T = 3 mois)")
    ax.legend(fontsize=8)
    save(fig, "03_pde_gamma_oscillations")

    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    h = 1 / df.nx.values
    for k, lab, c in (("err_price", "prix", "pde"), ("err_delta", "delta", "mc"),
                      ("err_gamma", "gamma", "mc_both")):
        ax.loglog(df.nx, df[k], "o-", color=color(c), label=lab, ms=4)
    ax.loglog(df.nx, df.err_price.values[0] * (h / h[0]) ** 2, ":", color=C.TEXT_2, lw=1,
              label=r"pente $-2$")
    ax.set_xlabel(r"points d'espace $N_x$ ($N_t = N_x/2$)"); ax.set_ylabel("erreur absolue")
    ax.set_title("Crank-Nicolson + Rannacher : convergence d'ordre 2")
    ax.legend(fontsize=8)
    save(fig, "02_pde_convergence")
    return {"order": order, "table": df.to_dict(orient="records"), "schemes": schemes}


def cost_for_accuracy(mc_res, pde_res, target=1e-3):
    """Temps de calcul pour une erreur de prix de `target` (1/10 de centime ici)."""
    out = {}
    for m in METHODS:
        a = mc_res["at_max_n"][m]
        # RMSE ~ c N^slope (slope mesurée : -1/2 en MC, ~ -1 en QMC) et temps ~ N
        out[m] = a["seconds"] * (a["rmse"] / target) ** (1 / abs(mc_res["slopes"][m]))
    df = pd.DataFrame(pde_res["table"])
    ok = df[df.err_price <= target]
    out["pde"] = float(ok.seconds.iloc[0]) if len(ok) else float("nan")
    out["pde_grid"] = [int(ok.nx.iloc[0]), int(ok.nt.iloc[0])] if len(ok) else None
    return {"target": target, "seconds": out}


# ---------------------------------------------------------------------------
# 3. Greeks
# ---------------------------------------------------------------------------
def greeks_comparison():
    g = bs.greeks(B["S0"], B["K"], B["T"], B["r"], B["q"], B["sigma"])
    m = mc.greeks_european(**B, n=1_000_000, rng=C.SEED + 1)
    p = fd.solve(**B, nx=800, nt=400)
    rows = [{"method": "analytique", "delta": g["delta"], "gamma": g["gamma"], "vega": g["vega"],
             "theta": g["theta"]},
            {"method": "EDP (Crank-Nicolson)", "delta": p.delta, "gamma": p.gamma,
             "vega": np.nan, "theta": p.theta}]
    lab = {"pathwise": "MC trajectoriel", "likelihood_ratio": "MC rapport de vraisemblance",
           "pathwise_lr": "MC mixte (pathwise-LR)", "finite_diff_crn": "MC diff. finies (CRN)"}
    se = {}
    for k, d in m.items():
        rows.append({"method": lab[k], **{gk: v[0] for gk, v in d.items()}})
        se[lab[k]] = {gk: v[1] for gk, v in d.items()}
    df = pd.DataFrame(rows)
    df.to_csv(C.TAB_DIR / "greeks.csv", index=False)
    return {"table": [{k: (None if isinstance(v, float) and np.isnan(v) else v) for k, v in r.items()}
                      for r in df.to_dict(orient="records")],
            "stderr": se, "n_paths": 1_000_000}


# ---------------------------------------------------------------------------
# 4. Options à barrière
# ---------------------------------------------------------------------------
def barriers():
    out = {}
    cases = {"down": C.BARRIER_DOWN, "up": C.BARRIER_UP}
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    rng = np.random.default_rng(C.SEED + 2)
    for ax, (d, H) in zip(axes, cases.items()):
        f = bs.down_and_out_call if d == "down" else bs.up_and_out_call
        exact = float(f(B["S0"], B["K"], H, B["T"], B["r"], B["q"], B["sigma"]))
        pde = [{"nx": nx, "nt": nt, "err": abs(fd.solve(**B, nx=nx, nt=nt, barrier=(d, H)).price - exact)}
               for nx, nt in C.PDE_GRIDS]
        rows = []
        for m in C.MC_BARRIER_STEPS:
            disc = mc.barrier_call(**B, H=H, n_paths=100_000, n_steps=m, direction=d, rng=rng, control=True)
            brg = mc.barrier_call(**B, H=H, n_paths=100_000, n_steps=m, direction=d, bridge=True, rng=rng, control=True)
            bgk = float(f(B["S0"], B["K"], bs.bgk_shift(H, B["sigma"], B["T"] / m, d),
                          B["T"], B["r"], B["q"], B["sigma"]))
            rows.append({"steps": m, "mc_discrete": disc.price, "se_discrete": disc.stderr,
                         "mc_bridge": brg.price, "se_bridge": brg.stderr, "bgk_discrete": bgk,
                         "sec_bridge": brg.seconds})
        df = pd.DataFrame(rows)
        df.to_csv(C.TAB_DIR / f"barrier_{d}.csv", index=False)
        vanilla = float(bs.price(B["S0"], B["K"], B["T"], B["r"], B["q"], B["sigma"]))
        p_fine = fd.solve(**B, nx=1600, nt=800, barrier=(d, H))
        out[d] = {"H": H, "exact_continuous": exact, "vanilla": vanilla,
                  "pde_fine": p_fine.price, "pde_delta": p_fine.delta, "pde_gamma": p_fine.gamma,
                  "pde_order": float(np.mean(np.log2(np.array([r["err"] for r in pde[:-1]])
                                                     / np.array([r["err"] for r in pde[1:]])))),
                  "pde_errors": pde, "mc": df.to_dict(orient="records")}
        ax.errorbar(df.steps, df.mc_discrete, yerr=1.96 * df.se_discrete, fmt="o-", ms=4,
                    color=color("mc"), label="MC, surveillance discrète")
        ax.plot(df.steps, df.bgk_discrete, "s--", ms=4, color=color("mc_cv"),
                label="formule continue + correction BGK")
        ax.errorbar(df.steps, df.mc_bridge, yerr=1.96 * df.se_bridge, fmt="^-", ms=4,
                    color=color("mc_both"), label="MC + pont brownien")
        ax.axhline(exact, color=C.TEXT, lw=1, ls=":", label="exact continu (= EDP)")
        ax.set_xscale("log")
        ax.set_xlabel("dates de surveillance m"); ax.set_ylabel("prix")
        ax.set_title(f"Call {'down' if d == 'down' else 'up'}-and-out, H = {H:g}")
        ax.legend(fontsize=7.5)
    save(fig, "04_barrier_monitoring")

    # profils prix / gamma en fonction du spot (EDP) contre formules fermées
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for d, H in cases.items():
        r = fd.solve(**B, nx=1600, nt=800, barrier=(d, H))
        m = (r.S > 60) & (r.S < 160)
        f = bs.down_and_out_call if d == "down" else bs.up_and_out_call
        c = color("mc") if d == "down" else color("mc_cv")
        axes[0].plot(r.S[m], r.V[m], color=c, label=f"{d}-and-out (EDP)")
        axes[0].plot(r.S[m][::40], f(r.S[m][::40], B["K"], H, B["T"], B["r"], B["q"], B["sigma"]),
                     "o", ms=3, color=C.TEXT)
        axes[1].plot(r.S[m], r.gamma_grid[m], color=c, label=f"{d}-and-out")
    S_ = np.linspace(60, 160, 300)
    axes[0].plot(S_, bs.price(S_, B["K"], B["T"], B["r"], B["q"], B["sigma"]), ":", color=C.TEXT_2,
                 lw=1, label="call vanille")
    axes[1].plot(S_, bs.greeks(S_, B["K"], B["T"], B["r"], B["q"], B["sigma"])["gamma"], ":",
                 color=C.TEXT_2, lw=1, label="call vanille")
    axes[0].set_title("Prix (points : formule fermée)"); axes[1].set_title(r"$\Gamma$ (EDP)")
    for a in axes:
        a.set_xlabel("spot S"); a.legend(fontsize=8)
    save(fig, "05_barrier_profiles")
    return out


# ---------------------------------------------------------------------------
# 5. Heston : validation, calibration, risque de modèle sur les exotiques
# ---------------------------------------------------------------------------
FO_PARAMS = dict(v0=0.0175, kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711)
FO_REF = 5.785155450  # Fang et Oosterlee (2008), S=K=100, T=1, r=q=0


def heston_validation():
    gl = float(heston.call_price(100, 100, 1.0, 0, 0, FO_PARAMS)[0])
    qd = float(heston.call_price_quad(100, 100, 1.0, 0, 0, FO_PARAMS))
    res = mc.heston_mc(100, 1.0, 0, 0, FO_PARAMS, {"call": lambda s: np.maximum(s - 100, 0)},
                       C.HESTON_MC_PATHS, C.HESTON_MC_STEPS_PER_YEAR, rng=C.SEED + 3)["call"]
    return {"fo_reference": FO_REF, "gauss_legendre": gl, "quad": qd,
            "mc_qe": res.price, "mc_qe_se": res.stderr, "mc_seconds": res.seconds}


def _smile_plot(surface, iv_model, name, title):
    q = surface.quotes.assign(iv_model=iv_model)
    Ts = sorted(q["T"].unique())
    ncol = 4
    nrow = int(np.ceil(len(Ts) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 2.6 * nrow), sharey=False)
    for ax, T in zip(axes.ravel(), Ts):
        g = q[q["T"] == T].sort_values("K")
        ax.plot(g.moneyness, 100 * g.iv, "o", ms=3.5, color=color("market"), label="marché")
        ax.plot(g.moneyness, 100 * g.iv_model, "-", color=color("heston"), label="Heston")
        ax.set_title(f"T = {T:.3f} an", fontsize=9)
        ax.tick_params(labelsize=8)
    for ax in axes.ravel()[len(Ts):]:
        ax.axis("off")
    axes.ravel()[0].legend(fontsize=8)
    fig.supxlabel("K / S0", fontsize=9); fig.supylabel("volatilité implicite (%)", fontsize=9)
    fig.suptitle(title, fontweight="bold")
    fig.tight_layout()
    save(fig, name)


def calibrations():
    out = {}
    surfaces = {"DAX": dl.load_dax(), "AH2010": dl.load_ah2010()}
    for i, (k, s) in enumerate(surfaces.items()):
        r = cal.calibrate(s, cal.default_starts(rng=C.SEED + 10 + i))
        # contrôle : inversion exacte (Brent) des prix du modèle calibré
        p = cal.model_prices(s, r["params"])
        iv_exact = np.array([bs.implied_vol(pp, s.spot, K, T, rr, qq, kd)
                             for pp, K, T, rr, qq, kd in zip(p, s.quotes.K, s.quotes["T"],
                                                             s.quotes.r, s.quotes.q, s.quotes.kind)])
        r["max_newton_vs_brent"] = float(np.nanmax(np.abs(iv_exact - np.array(r["iv_model"]))))
        r["n_nan_brent"] = int(np.isnan(iv_exact).sum())
        err = (np.array(r["iv_model"]) - s.quotes.iv.values) * 100
        by_T = (s.quotes.assign(err=err).groupby("T").err
                .apply(lambda e: float(np.sqrt(np.mean(e**2)))).to_dict())
        r["rmse_by_maturity"] = {f"{t:.4f}": v for t, v in by_T.items()}
        r["label"], r["source"], r["spot"] = s.label, s.source, s.spot
        r["n_maturities"] = int(s.quotes["T"].nunique())
        r["n_strikes"] = int(s.quotes.K.nunique())
        _smile_plot(s, r["iv_model"], f"0{6 + i}_calibration_{k.lower()}",
                    f"Heston calibré : {s.label}")
        pd.DataFrame({"T": s.quotes["T"], "K": s.quotes.K, "iv_market": s.quotes.iv,
                      "iv_heston": r["iv_model"], "err_volpts": err}).to_csv(
            C.TAB_DIR / f"calibration_{k.lower()}.csv", index=False)
        # stabilité : on retire la maturité la plus courte
        Tmin = s.quotes["T"].min()
        s2 = dl.Surface(s.name, s.label, s.spot,
                        s.quotes[s.quotes["T"] > Tmin].reset_index(drop=True), s.source)
        r2 = cal.calibrate(s2, cal.default_starts(rng=C.SEED + 20 + i, n_random=2))
        r["without_shortest"] = {"T_removed": float(Tmin), "params": r2["params"],
                                 "rmse_volpts": r2["rmse_volpts"], "feller": r2["feller"]}
        for big in ("iv_model",):
            r.pop(big)
        out[k] = r
    return out


def exotic_model_risk(dax_params):
    """Barrières 1 an sur le DAX : Heston calibré contre Black-Scholes."""
    s = dl.load_dax()
    S0, T = s.spot, 1.0
    r = dl.zero_rate_dax(T)
    q = 0.0
    K = S0
    atm_iv = float(bs.implied_vol(heston.call_price(S0, K, T, r, q, dax_params)[0], S0, K, T, r, q))
    cases = {"DO_085": (0.85 * S0, "down"), "DO_095": (0.95 * S0, "down"),
             "UO_115": (1.15 * S0, "up"), "UO_130": (1.30 * S0, "up")}
    res = mc.heston_mc(S0, T, r, q, dax_params, {"call": lambda x: np.maximum(x - K, 0)},
                       C.HESTON_MC_PATHS, C.HESTON_MC_STEPS_PER_YEAR, rng=C.SEED + 4,
                       barrier={k: (H, d, K) for k, (H, d) in cases.items()})
    fourier = float(heston.call_price(S0, K, T, r, q, dax_params)[0])
    rows = []
    for k, (H, d) in cases.items():
        f = bs.down_and_out_call if d == "down" else bs.up_and_out_call
        bs_atm = float(f(S0, K, H, T, r, q, atm_iv))
        # vol implicite du modèle au niveau de la barrière (choix d'un trader « smile-aware »)
        iv_H = float(bs.implied_vol(
            heston.call_price(S0, H, T, r, q, dax_params)[0] if H > S0 * np.exp(r * T)
            else heston.put_price(S0, H, T, r, q, dax_params)[0],
            S0, H, T, r, q, "call" if H > S0 * np.exp(r * T) else "put"))
        bs_H = float(f(S0, K, H, T, r, q, iv_H))
        hm = res[k]
        rows.append({"case": k, "H": H, "H_over_S0": H / S0, "heston_mc": hm.price, "heston_se": hm.stderr,
                     "bs_atm_vol": bs_atm, "bs_barrier_vol": bs_H, "iv_at_barrier": iv_H,
                     "rel_diff_atm": bs_atm / hm.price - 1, "rel_diff_barrier_vol": bs_H / hm.price - 1})
    df = pd.DataFrame(rows)
    df.to_csv(C.TAB_DIR / "exotic_model_risk.csv", index=False)

    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    x = np.arange(len(df))
    w = 0.27
    ax.bar(x - w, df.heston_mc, w, color=color("heston"), label="Heston calibré (MC QE)",
           yerr=1.96 * df.heston_se)
    ax.bar(x, df.bs_atm_vol, w, color=color("mc_cv"), label="Black-Scholes, vol ATM")
    ax.bar(x + w, df.bs_barrier_vol, w, color=color("mc_anti"), label="Black-Scholes, vol au niveau H")
    ax.set_xticks(x, [f"{'down' if c.startswith('DO') else 'up'}-out\nH = {h:.0%} S0"
                      for c, h in zip(df.case, df.H_over_S0)])
    ax.set_ylabel("prix (points d'indice)")
    ax.set_title("Calls à barrière 1 an sur le DAX : le choix du modèle compte")
    ax.legend(fontsize=8)
    save(fig, "08_exotic_model_risk")
    # robustesse à la discrétisation : 252 contre 1 000 pas (60 000 trajectoires)
    steps_check = {}
    for n_steps in (252, 1000):
        rr = mc.heston_mc(S0, T, r, q, dax_params, {}, 60_000, n_steps, rng=C.SEED + 5,
                          barrier={k: (H, d, K) for k, (H, d) in cases.items()})
        steps_check[str(n_steps)] = {k: [v.price, v.stderr] for k, v in rr.items()}
    return {"S0": S0, "K": K, "T": T, "r": r, "atm_iv_heston": atm_iv, "steps_check": steps_check,
            "vanilla_fourier": fourier, "vanilla_mc": res["call"].price, "vanilla_mc_se": res["call"].stderr,
            "mc_seconds": res["call"].seconds, "paths": C.HESTON_MC_PATHS,
            "steps": C.HESTON_MC_STEPS_PER_YEAR, "table": df.to_dict(orient="records")}
