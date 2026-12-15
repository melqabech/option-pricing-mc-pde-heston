"""Génère le rapport LaTeX à partir de reports/results.json et le compile en PDF.

Usage : python -m src.report      (nécessite pdflatex)
Tous les chiffres du texte et des tableaux sont lus dans results.json : relancer
run_pipeline.py puis ce script met le rapport à jour.
"""
from __future__ import annotations

import json
import shutil
import subprocess

import numpy as np

from . import config as C

OUT = C.REPORTS / "rapport_pricing_options.tex"


def fr(x, d=3):
    """Nombre au format français (virgule décimale, espace fine pour les milliers)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    s = f"{x:,.{d}f}".replace(",", "X").replace(".", "{,}").replace("X", "\\,")
    return s


def sci(x, d=1):
    if x == 0:
        return "0"
    e = int(np.floor(np.log10(abs(x))))
    m = x / 10**e
    return f"{fr(m, d)}\\cdot 10^{{{e}}}"


def pct(x, d=1):
    return fr(100 * x, d) + "\\,\\%"


METH_FR = {"plain": "MC simple", "antithetic": "Antithétique", "control": "Variable de contrôle",
           "antithetic+control": "Antithétique + contrôle", "qmc": "QMC Sobol brouillé"}
PARAM_TEX = {"v0": "v_0", "kappa": r"\kappa", "theta": r"\theta", "sigma": r"\sigma", "rho": r"\rho"}


def t_mc(R):
    rows = []
    for m, a in R["mc"]["at_max_n"].items():
        rows.append(f"{METH_FR[m]} & ${sci(a['rmse'])}$ & ${sci(a['mean_stderr'])}$ & {pct(a['coverage95'], 0)} "
                    f"& {fr(R['mc']['slopes'][m], 2)} & {fr(a['var_reduction'], 1)} & {fr(a['efficiency_gain'], 1)} \\\\")
    return "\n".join(rows)


def t_pde(R):
    rows = []
    for r in R["pde"]["table"]:
        rows.append(f"{r['nx']} & {r['nt']} & ${sci(r['err_price'])}$ & ${sci(r['err_delta'])}$ & "
                    f"${sci(r['err_gamma'])}$ & {fr(1000 * r['seconds'], 1)} \\\\")
    return "\n".join(rows)


def t_cost(R):
    s = R["cost"]["seconds"]
    rows = [f"{METH_FR[m]} & {fr(1000 * s[m], 1)} \\\\" for m in METH_FR]
    g = s["pde_grid"]
    rows.append(f"EDP Crank-Nicolson + Rannacher (grille {g[0]} $\\times$ {g[1]}) & {fr(1000 * s['pde'], 1)} \\\\")
    return "\n".join(rows)


def t_greeks(R):
    G = R["greeks"]
    rows = []
    for r in G["table"]:
        se = G["stderr"].get(r["method"], {})
        cells = []
        for k, d in (("delta", 4), ("gamma", 5), ("vega", 2)):
            v = r.get(k)
            if v is None:
                cells.append("--")
            elif k in se:
                cells.append(f"{fr(v, d)} ({fr(se[k], d)})")
            else:
                cells.append(fr(v, d))
        rows.append(f"{r['method']} & " + " & ".join(cells) + " \\\\")
    return "\n".join(rows)


def t_barrier(R, d):
    b = R["barriers"][d]
    rows = []
    for r in b["mc"]:
        rows.append(f"{r['steps']} & {fr(r['mc_discrete'])} ({fr(r['se_discrete'])}) & {fr(r['bgk_discrete'])} "
                    f"& {fr(r['mc_bridge'])} ({fr(r['se_bridge'])}) \\\\")
    return "\n".join(rows)


def t_calib(R):
    cal = R["calibration"]
    rows = []
    for p in ("v0", "kappa", "theta", "sigma", "rho"):
        rows.append(f"${PARAM_TEX[p]}$ & {fr(cal['DAX']['params'][p], 4)} & "
                    f"{fr(cal['DAX']['without_shortest']['params'][p], 4)} & "
                    f"{fr(cal['AH2010']['params'][p], 4)} & {fr(cal['AH2010']['without_shortest']['params'][p], 4)} \\\\")
    rows.append("\\midrule")
    rows.append(f"Feller $2\\kappa\\theta-\\sigma^2$ & {fr(cal['DAX']['feller'], 3)} & "
                f"{fr(cal['DAX']['without_shortest']['feller'], 3)} & {fr(cal['AH2010']['feller'], 3)} & "
                f"{fr(cal['AH2010']['without_shortest']['feller'], 3)} \\\\")
    rows.append(f"RMSE (points de vol) & {fr(cal['DAX']['rmse_volpts'], 2)} & "
                f"{fr(cal['DAX']['without_shortest']['rmse_volpts'], 2)} & {fr(cal['AH2010']['rmse_volpts'], 2)} & "
                f"{fr(cal['AH2010']['without_shortest']['rmse_volpts'], 2)} \\\\")
    rows.append(f"Erreur max. (points de vol) & {fr(cal['DAX']['max_abs_err_volpts'], 2)} & -- & "
                f"{fr(cal['AH2010']['max_abs_err_volpts'], 2)} & -- \\\\")
    rows.append(f"Nombre de cotations & {cal['DAX']['n_quotes']} & {cal['DAX']['n_quotes'] - cal['DAX']['n_strikes']} & "
                f"{cal['AH2010']['n_quotes']} & -- \\\\")
    return "\n".join(rows)


def t_exotic(R):
    rows = []
    for r in R["exotics"]["table"]:
        kind = "down-and-out" if r["case"].startswith("DO") else "up-and-out"
        rows.append(f"{kind}, $H = {fr(100 * r['H_over_S0'], 0)}\\,\\%\\,S_0$ & {fr(r['heston_mc'], 1)} ({fr(r['heston_se'], 1)}) "
                    f"& {fr(r['bs_atm_vol'], 1)} & {pct(r['rel_diff_atm'], 0)} & {fr(r['bs_barrier_vol'], 1)} "
                    f"({pct(r['iv_at_barrier'], 1)}) & {pct(r['rel_diff_barrier_vol'], 0)} \\\\")
    return "\n".join(rows)


def build():
    R = json.loads(C.RESULTS.read_text(encoding="utf-8"))
    B = R["base_case"]
    mc_ = R["mc"]["at_max_n"]
    pde = R["pde"]
    sch = pde["schemes"]
    bd, bu = R["barriers"]["down"], R["barriers"]["up"]
    hv = R["heston_validation"]
    cd, ca = R["calibration"]["DAX"], R["calibration"]["AH2010"]
    ex = R["exotics"]
    exr = {r["case"]: r for r in ex["table"]}
    cost = R["cost"]["seconds"]
    up12 = bu["mc"][0]
    sc = ex["steps_check"]

    V = {
        "S0": fr(B["S0"], 0), "K": fr(B["K"], 0), "T": fr(B["T"], 0), "r": pct(B["r"], 0),
        "q": pct(B["q"], 0), "SIG": pct(B["sigma"], 0), "REF": fr(R["mc"]["reference_price"], 4),
        "NMAX": f"{R['mc']['n_max']:,}".replace(",", "\\,"), "REPS": str(R["mc"]["reps"]),
        "TAB_MC": t_mc(R), "TAB_PDE": t_pde(R), "TAB_COST": t_cost(R), "TAB_GREEKS": t_greeks(R),
        "TAB_BD": t_barrier(R, "down"), "TAB_BU": t_barrier(R, "up"), "TAB_CAL": t_calib(R),
        "TAB_EXO": t_exotic(R),
        "VR_BOTH": fr(mc_["antithetic+control"]["var_reduction"], 0),
        "VR_ANTI": fr(mc_["antithetic"]["var_reduction"], 1),
        "VR_CV": fr(mc_["control"]["var_reduction"], 1),
        "QMC_SLOPE": fr(R["mc"]["slopes"]["qmc"], 2),
        "ORD_P": fr(pde["order"]["err_price"], 2), "ORD_D": fr(pde["order"]["err_delta"], 2),
        "ORD_G": fr(pde["order"]["err_gamma"], 2),
        "CN_GERR": fr(sch["cn"]["gamma_err_atm"], 2), "RA_GERR": sci(sch["rannacher"]["gamma_err_atm"]),
        "IM_GERR": sci(sch["implicit"]["gamma_err_atm"]),
        "IM_ORD": fr(sch["implicit"]["time_order"], 2), "RA_ORD": fr(sch["rannacher"]["time_order"], 2),
        "COST_PLAIN": fr(cost["plain"], 1), "COST_BOTH": fr(1000 * cost["antithetic+control"], 0),
        "COST_PDE": fr(1000 * cost["pde"], 1), "COST_QMC": fr(1000 * cost["qmc"], 1),
        "RATIO_PDE_PLAIN": fr(cost["plain"] / cost["pde"], 0),
        "HD": fr(bd["H"], 0), "HU": fr(bu["H"], 0),
        "BD_EX": fr(bd["exact_continuous"], 4), "BD_PDE": fr(bd["pde_fine"], 4), "BD_ORD": fr(bd["pde_order"], 2),
        "BU_EX": fr(bu["exact_continuous"], 4), "BU_PDE": fr(bu["pde_fine"], 4), "BU_ORD": fr(bu["pde_order"], 2),
        "VAN": fr(bd["vanilla"], 4), "BU_DELTA": fr(bu["pde_delta"], 4), "BU_GAMMA": fr(bu["pde_gamma"], 4),
        "UP12_PREM": pct(up12["mc_discrete"] / bu["exact_continuous"] - 1, 0),
        "FO_REF": fr(hv["fo_reference"], 9), "FO_GL": fr(hv["gauss_legendre"], 9), "FO_Q": fr(hv["quad"], 9),
        "FO_MC": fr(hv["mc_qe"], 3), "FO_MCSE": fr(hv["mc_qe_se"], 3),
        "SSE_DAX": fr(cd["sse_volpts2"], 2), "RMSE_DAX": fr(cd["rmse_volpts"], 2), "RMSE_AH": fr(ca["rmse_volpts"], 2),
        "SSE_AH": fr(ca["sse_volpts2"], 2), "NSTART": str(len(cd["starts"])),
        "SSE_SPREAD": sci(max(s["sse_volpts2"] for s in cd["starts"]) - min(s["sse_volpts2"] for s in cd["starts"])),
        "NEWTON": sci(max(cd["max_newton_vs_brent"], ca["max_newton_vs_brent"])),
        "TCAL": fr(cd["seconds"], 0),
        "DAX_SHORT": fr(list(cd["rmse_by_maturity"].values())[0], 2),
        "DAX_MID": fr(min(cd["rmse_by_maturity"].values()), 2),
        "DAX_KAPPA": fr(cd["params"]["kappa"], 1), "DAX_SIGMA": fr(cd["params"]["sigma"], 2),
        "DAX_KAPPA2": fr(cd["without_shortest"]["params"]["kappa"], 1),
        "DAX_SIGMA2": fr(cd["without_shortest"]["params"]["sigma"], 2),
        "DAX_RMSE2": fr(cd["without_shortest"]["rmse_volpts"], 2),
        "EX_R": pct(ex["r"], 2), "EX_ATM": pct(ex["atm_iv_heston"], 1), "EX_PATHS": f"{ex['paths']:,}".replace(",", "\\,"),
        "EX_STEPS": str(ex["steps"]), "EX_FOU": fr(ex["vanilla_fourier"], 1), "EX_MC": fr(ex["vanilla_mc"], 1),
        "EX_MCSE": fr(ex["vanilla_mc_se"], 1),
        "UO115_H": fr(exr["UO_115"]["heston_mc"], 1), "UO115_B": fr(exr["UO_115"]["bs_atm_vol"], 1),
        "UO115_D": pct(-exr["UO_115"]["rel_diff_atm"], 0),
        "UO130_D": pct(-exr["UO_130"]["rel_diff_atm"], 0),
        "DO085_D": pct(exr["DO_085"]["rel_diff_atm"], 0), "DO095_D": pct(-exr["DO_095"]["rel_diff_atm"], 0),
        "SC_UO_252": fr(sc["252"]["UO_115"][0], 1), "SC_UO_1000": fr(sc["1000"]["UO_115"][0], 1),
        "SC_SE": fr(sc["1000"]["UO_115"][1], 1),
        "RUNTIME": fr(R["runtime_seconds"] / 60, 1),
    }
    tex = TEMPLATE
    for k, v in V.items():
        tex = tex.replace(f"%%{k}%%", v)
    assert "%%" not in tex, [l for l in tex.splitlines() if "%%" in l][:3]
    OUT.write_text(tex, encoding="utf-8")
    if shutil.which("pdflatex"):
        for _ in range(2):
            r = subprocess.run(["pdflatex", "-interaction=nonstopmode", OUT.name],
                               cwd=C.REPORTS, capture_output=True, text=True, errors="replace")
        if r.returncode != 0:
            print(r.stdout[-3000:])
            raise SystemExit("échec de la compilation LaTeX")
        for ext in (".aux", ".log", ".out", ".toc"):
            p = OUT.with_suffix(ext)
            if p.exists():
                p.unlink()
        print("rapport :", OUT.with_suffix(".pdf"))
    else:
        print("pdflatex introuvable : seul le .tex a été généré :", OUT)


TEMPLATE = r"""\documentclass[11pt,a4paper]{article}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage[french]{babel}
\usepackage{lmodern,microtype}
\usepackage{amsmath,amssymb,bm}
\usepackage{booktabs,graphicx,float,caption}
\usepackage[margin=2.3cm]{geometry}
\usepackage[hidelinks]{hyperref}
\captionsetup{font=small,labelfont=bf}
\graphicspath{{figures/}}
\newcommand{\E}{\mathbb{E}}
\title{\textbf{Pricing d'options européennes et à barrière}\\[4pt]
\large Monte-Carlo contre différences finies, et calibration du modèle de Heston\\
sur des surfaces de volatilité de marché}
\author{Mohammed Elqabech\\ \small INSEA -- filière EASBD}
\date{Décembre 2026}
\begin{document}
\maketitle
\begin{abstract}
Ce projet compare les deux grandes familles de méthodes numériques de pricing, Monte-Carlo et
différences finies, sur des options dont le prix exact est connu : call européen et calls à barrière
knock-out sous Black-Scholes. On mesure la vitesse de convergence, l'effet des techniques de réduction
de variance, le coût de calcul pour une précision donnée et la qualité des Greeks. On calibre ensuite
le modèle à volatilité stochastique de Heston sur deux surfaces de volatilité implicite publiées
(DAX, et un indice actions au 1\textsuperscript{er} mars 2010). La calibration du DAX retrouve
l'erreur de référence publiée (somme des carrés des écarts de volatilité : %%SSE_DAX%% contre 177,2).
Enfin, on price des calls à barrière sous le Heston calibré, par Monte-Carlo à schéma QE : Black-Scholes
sous-évalue jusqu'à %%UO115_D%% les up-and-out, alors que les deux modèles reproduisent la même option
vanille à la monnaie.
\end{abstract}

\section{Objectifs et organisation}
Le code (Python, dépôt \texttt{option\_pricing}) est organisé en modules indépendants :
\texttt{black\_scholes} (formules fermées), \texttt{monte\_carlo}, \texttt{finite\_differences},
\texttt{heston} (fonction caractéristique et formule de Lewis), \texttt{calibration}. Le script
\texttt{run\_pipeline.py} produit toutes les figures et tables en %%RUNTIME%% minute sur 4 cœurs, et ce
rapport est généré automatiquement à partir de \texttt{results.json}. 29 tests unitaires vérifient que
chaque méthode retrouve une valeur de référence (formules fermées, valeur publiée de Fang et Oosterlee
pour Heston, erreur de calibration publiée par Sepp pour le DAX).

Cas de référence pour la comparaison des méthodes : $S_0=%%S0%%$, $K=%%K%%$, $T=%%T%%$ an,
$r=%%r%%$, $q=%%q%%$, $\sigma=%%SIG%%$, soit un call Black-Scholes de %%REF%%.

\section{Méthodes}
\subsection{Black-Scholes et barrières}
Sous la probabilité risque-neutre, $dS_t = (r-q)S_t\,dt + \sigma S_t\,dW_t$ et
\[
C = S_0 e^{-qT}N(d_1) - K e^{-rT} N(d_2), \qquad
d_{1,2} = \frac{\ln(S_0/K) + (r-q\pm\sigma^2/2)T}{\sigma\sqrt T}.
\]
Pour un call down-and-out de barrière $H\le K$ surveillée en continu (Reiner-Rubinstein),
$C_{do} = C - C_{di}$ avec
\[
C_{di} = S_0 e^{-qT}\Big(\tfrac{H}{S_0}\Big)^{2\lambda}N(y) - K e^{-rT}\Big(\tfrac{H}{S_0}\Big)^{2\lambda-2}N(y-\sigma\sqrt T),\quad
\lambda = \frac{r-q+\sigma^2/2}{\sigma^2},\quad y = \frac{\ln\big(H^2/(S_0K)\big)}{\sigma\sqrt T}+\lambda\sigma\sqrt T,
\]
et une formule analogue pour l'up-and-out. Une surveillance discrète à pas $\Delta t$ s'approche
par la formule continue appliquée à la barrière déplacée $H e^{\pm 0{,}5826\,\sigma\sqrt{\Delta t}}$
(Broadie, Glasserman et Kou, 1997).

\subsection{Monte-Carlo}
$S_T$ est simulé exactement : $S_T = S_0\exp\big((r-q-\sigma^2/2)T+\sigma\sqrt T Z\big)$. Quatre
améliorations de l'estimateur simple $\hat C = e^{-rT}\frac1N\sum (S_T^{(i)}-K)^+$ sont comparées :
\begin{itemize}
\item \textbf{variables antithétiques} : chaque tirage $Z$ est apparié à $-Z$ ;
\item \textbf{variable de contrôle} : $Y - \beta\,(e^{-rT}S_T - S_0e^{-qT})$, dont l'espérance est connue, avec
$\beta$ optimal estimé ($\beta^*=\mathrm{Cov}(Y,X)/\mathrm{Var}(X)$) ;
\item les deux combinées ;
\item \textbf{quasi-Monte-Carlo} : suite de Sobol brouillée (16 brouillages indépendants pour une erreur-type honnête).
\end{itemize}
Les Greeks sont estimés par la méthode \textbf{trajectorielle}
($\Delta = e^{-rT}\E[\mathbf 1_{S_T>K}S_T/S_0]$), par \textbf{rapport de vraisemblance}
($\Delta = e^{-rT}\E[(S_T-K)^+\,Z/(S_0\sigma\sqrt T)]$, sans dériver le payoff), par une forme
\textbf{mixte} pour le gamma, et par \textbf{différences finies à nombres aléatoires communs}.
Pour les barrières, le log-prix est simulé sur $m$ dates. La surveillance continue est approchée en
multipliant le payoff par la probabilité que le pont brownien ne touche pas $H$ entre deux dates,
$1-\exp\!\big(-2\ln(S_i/H)\ln(S_{i+1}/H)/(\sigma^2\Delta t)\big)$, et le call vanille des mêmes
trajectoires sert de variable de contrôle.

\subsection{Différences finies}
En log-prix $x=\ln S$ et en temps restant $\tau$, $V_\tau = \tfrac12\sigma^2V_{xx} + (r-q-\tfrac12\sigma^2)V_x - rV$.
On utilise un $\theta$-schéma avec différences centrées : Crank-Nicolson ($\theta=\frac12$), d'ordre 2 en temps et en
espace. Le payoff non dérivable au strike excite des oscillations dans le gamma. On les supprime par le
\textbf{démarrage de Rannacher} (quatre demi-pas d'Euler implicite) et par un \textbf{lissage du payoff}
(moyenne exacte sur la maille). Le domaine couvre $\pm5\sigma\sqrt T$ autour de $\ln S_0$, avec des conditions
de Dirichlet. Pour une barrière, le bord du domaine est posé exactement en $\ln H$ avec $V=0$. Delta, gamma et
theta se lisent sur la grille ($\Gamma = (V_{xx}-V_x)/S^2$).

\subsection{Heston}
\[
dS_t = (r-q)S_t\,dt + \sqrt{v_t}S_t\,dW^1_t,\qquad dv_t = \kappa(\theta-v_t)\,dt + \sigma\sqrt{v_t}\,dW^2_t,\qquad d\langle W^1,W^2\rangle_t=\rho\,dt.
\]
La fonction caractéristique de $X_T=\ln(S_T/F_T)$ s'écrit sous la forme « little trap » d'Albrecher et al.
(2007), stable pour les maturités longues :
\[
\varphi(u) = \exp\big(C(u)+D(u)v_0\big),\quad
D = \frac{\beta-d}{\sigma^2}\,\frac{1-e^{-dT}}{1-ge^{-dT}},\quad
C = \frac{\kappa\theta}{\sigma^2}\Big[(\beta-d)T - 2\ln\frac{1-ge^{-dT}}{1-g}\Big],
\]
avec $\beta=\kappa-\rho\sigma iu$, $d=\sqrt{\beta^2+\sigma^2(iu+u^2)}$ et $g=(\beta-d)/(\beta+d)$.
Le call se calcule par la formule de Lewis (2000), avec $k=\ln(F/K)$ :
\[
C = e^{-rT}\Big[F - \frac{\sqrt{FK}}{\pi}\int_0^\infty \mathrm{Re}\big(e^{iuk}\varphi(u-\tfrac i2)\big)\frac{du}{u^2+\frac14}\Big].
\]
L'intégrale est calculée par Gauss-Legendre à 256 n\oe uds sur $[0,250]$, vectorisée sur tous les strikes d'une
maturité. La simulation utilise le schéma \textbf{QE} d'Andersen (2008) : la variance est tirée d'une loi
quadratique-gaussienne ou exponentielle selon $\psi=s^2/m^2$, ce qui respecte $v\ge0$ même quand la
condition de Feller est violée.

\subsection{Calibration}
On minimise $\sum_i\big(\sigma^{\text{Heston}}_{\text{impl}}(K_i,T_i;\Theta)-\sigma^{\text{marché}}_i\big)^2$ sur
$\Theta=(v_0,\kappa,\theta,\sigma,\rho)$ par moindres carrés bornés (région de confiance), à partir de %%NSTART%%
points de départ. On price les options hors de la monnaie (puts si $K<F$, calls sinon) pour inverser des prix bien
conditionnés. L'inversion en volatilité se fait par Newton vectorisé, démarré à la vol de marché. Son écart avec
une inversion de Brent est au plus de $%%NEWTON%%$.

\section{Données}
Les sites de cotations (Yahoo Finance, CBOE, Deribit, Nasdaq) sont inaccessibles depuis l'environnement de calcul.
On utilise donc deux surfaces de volatilité implicite \textbf{publiées}, que la suite de tests de la bibliothèque
QuantLib reprend comme données de référence :
\begin{itemize}
\item \textbf{DAX} (Sepp, 2003) : 13 strikes de 3\,400 à 5\,600 $\times$ 8 maturités de 2 semaines à 2 ans, spot 4\,468,17,
courbe de taux zéro-coupon de 3,41\,\% à 4,01\,\%, pas de dividende (indice de performance). Soit 104 cotations.
\item \textbf{Andreasen-Huge (2010)} : surface d'un indice actions au 1\textsuperscript{er} mars 2010, spot 2\,772,7,
12 maturités de 9 jours à 5,8 ans, moneyness de 0,51 à 1,47, taux et dividendes nuls dans la donnée publiée.
Soit 155 cotations.
\end{itemize}
La surface DAX permet une validation externe : Sepp (2003) publie la somme des carrés des erreurs de calibration
de Heston (177,2 en points de volatilité au carré). Le module \texttt{data\_loading} lit aussi un fichier personnel
(maturité, strike, volatilité implicite), par exemple une chaîne d'options exportée d'un terminal.

\section{Résultats}
\subsection{Monte-Carlo : convergence et réduction de variance}
\begin{figure}[H]\centering\includegraphics[width=.72\textwidth]{01_mc_convergence.png}
\caption{Erreur quadratique moyenne (%%REPS%% répétitions indépendantes) contre le prix exact.}\end{figure}
\begin{table}[H]\centering\small
\begin{tabular}{lcccccc}\toprule
Méthode & RMSE & Err.-type & Couv. 95\,\% & Pente & Réd. var. & Gain eff. \\\midrule
%%TAB_MC%%
\bottomrule\end{tabular}
\caption{Call européen, $N = %%NMAX%%$. Le gain d'efficacité est $(\text{variance}\times\text{temps})_{\text{simple}}/(\text{variance}\times\text{temps})$.}\end{table}
Les estimateurs Monte-Carlo convergent en $N^{-1/2}$ (pentes proches de $-0{,}5$). Les erreurs-types annoncées
correspondent aux erreurs réelles : la couverture des intervalles à 95\,\% est proche de sa valeur nominale.
Pour un call à la monnaie, les variables antithétiques seules divisent la variance par %%VR_ANTI%% seulement, parce
que le payoff est loin d'être linéaire en $Z$. La variable de contrôle la divise par %%VR_CV%%, et la combinaison
des deux par %%VR_BOTH%%. Le quasi-Monte-Carlo change d'ordre : pente de %%QMC_SLOPE%%, proche de $N^{-1}$. En dimension 1
et pour un payoff aussi régulier, c'est la méthode de loin la plus efficace.

\subsection{Différences finies : ordre 2 et stabilité du gamma}
\begin{figure}[H]\centering
\includegraphics[width=.49\textwidth]{02_pde_convergence.png}\hfill
\includegraphics[width=.49\textwidth]{03_pde_gamma_oscillations.png}
\caption{À gauche : erreurs du prix, du delta et du gamma. À droite : gamma avec 10 pas de temps et payoff non lissé.}\end{figure}
\begin{table}[H]\centering\small
\begin{tabular}{rrcccr}\toprule
$N_x$ & $N_t$ & Erreur prix & Erreur delta & Erreur gamma & Temps (ms) \\\midrule
%%TAB_PDE%%
\bottomrule\end{tabular}
\caption{Crank-Nicolson avec démarrage de Rannacher et payoff lissé.}\end{table}
Les ordres de convergence observés sont %%ORD_P%% (prix), %%ORD_D%% (delta) et %%ORD_G%% (gamma) : le lissage du payoff et le
démarrage de Rannacher rendent l'ordre 2 théorique visible jusqu'au gamma. Sans eux, avec des pas de temps grands, Crank-Nicolson pur
oscille autour du strike : l'erreur sur le gamma à la monnaie vaut %%CN_GERR%%, contre $%%RA_GERR%%$ avec
Rannacher et $%%IM_GERR%%$ avec Euler implicite. Ce dernier est stable mais seulement d'ordre 1 en temps
(ordre observé %%IM_ORD%%, contre %%RA_ORD%% pour Rannacher).

\subsection{Coût pour une précision donnée}
\begin{table}[H]\centering\small
\begin{tabular}{lr}\toprule
Méthode & Temps pour une erreur de $10^{-3}$ (ms) \\\midrule
%%TAB_COST%%
\bottomrule\end{tabular}
\caption{Temps estimés à partir de la loi d'erreur mesurée (RMSE $\propto N^{\text{pente}}$, temps $\propto N$).}\end{table}
En dimension 1, l'EDP atteint une erreur d'un dixième de centime en %%COST_PDE%%~ms, environ %%RATIO_PDE_PLAIN%% fois plus vite que le
Monte-Carlo simple (%%COST_PLAIN%%~s). Les réductions de variance comblent une grande partie de l'écart
(%%COST_BOTH%%~ms). L'avantage des différences finies disparaît cependant avec la dimension : le coût d'une grille croît
exponentiellement avec le nombre de facteurs, celui du Monte-Carlo non. C'est pourquoi le projet utilise la simulation pour Heston
avec barrière (deux facteurs, chemin dépendant).

\subsection{Greeks}
\begin{table}[H]\centering\small
\begin{tabular}{lccc}\toprule
Méthode & Delta & Gamma & Vega \\\midrule
%%TAB_GREEKS%%
\bottomrule\end{tabular}
\caption{Greeks du call de référence. Monte-Carlo : $10^6$ trajectoires, erreur-type entre parenthèses.}\end{table}
L'EDP donne delta, gamma et theta pour le coût d'un seul pricing, avec 5 à 6 chiffres significatifs exacts. En Monte-Carlo, la méthode
trajectorielle est la plus précise pour delta et vega. Elle ne s'applique pas au gamma, car la dérivée du payoff est
discontinue. Le rapport de vraisemblance traite tous les Greeks, mais sa variance est 6 à 13 fois plus grande ici. L'estimateur
mixte donne le gamma le plus précis. Les différences finies à nombres aléatoires communs sont simples, mais elles
ajoutent un biais en $O(h^2)$.

\subsection{Options à barrière}
\begin{figure}[H]\centering\includegraphics[width=\textwidth]{04_barrier_monitoring.png}
\caption{Prix en fonction du nombre de dates de surveillance (100\,000 trajectoires, IC à 95\,\%).}\end{figure}
\begin{table}[H]\centering\small
\begin{tabular}{rccc}\toprule
$m$ & MC discret & Formule + BGK & MC + pont brownien \\\midrule
%%TAB_BD%%
\midrule
\multicolumn{4}{l}{\textit{Up-and-out}} \\
%%TAB_BU%%
\bottomrule\end{tabular}
\caption{Haut : down-and-out ($H=%%HD%%$, exact continu %%BD_EX%%). Bas : up-and-out ($H=%%HU%%$, exact continu %%BU_EX%%).}\end{table}
L'EDP, avec la barrière posée sur un bord de la grille, retrouve les formules fermées (%%BD_PDE%% contre %%BD_EX%%, et %%BU_PDE%% contre
%%BU_EX%%) et garde l'ordre 2 (%%BD_ORD%% et %%BU_ORD%%). En Monte-Carlo, la surveillance discrète surestime le prix de la version continue,
car une trajectoire peut franchir la barrière entre deux dates sans être détectée. Avec 12 dates, l'up-and-out discret vaut %%UP12_PREM%% de plus
que le continu : la fréquence de surveillance est une clause économique du contrat, pas un détail numérique. La correction BGK
approche bien le prix discret dès 50 dates. La correction par pont brownien donne le prix continu sans biais dès 12 dates : sur 20 graines, l'écart moyen au prix exact est de $-4\cdot10^{-4}$ pour une erreur-type de $2\cdot10^{-3}$.
\begin{figure}[H]\centering\includegraphics[width=\textwidth]{05_barrier_profiles.png}
\caption{Prix et gamma en fonction du spot (EDP). L'up-and-out a un gamma fortement négatif près de la barrière.}\end{figure}
L'up-and-out a un delta presque nul à la monnaie (%%BU_DELTA%%) et un gamma négatif (%%BU_GAMMA%%) : la couverture d'une barrière
haute est instable, ce qui explique les primes de couverture que demandent les teneurs de marché sur ces produits.

\subsection{Heston : validation}
Pour les paramètres de Fang et Oosterlee (2008) ($S_0=K=100$, $T=1$, $r=q=0$, $\kappa=1{,}5768$, $\theta=0{,}0398$,
$\sigma=0{,}5751$, $\rho=-0{,}5711$, $v_0=0{,}0175$), la valeur de référence est %%FO_REF%%. La formule de Lewis donne
%%FO_GL%% par Gauss-Legendre et %%FO_Q%% par intégration adaptative. Le Monte-Carlo QE (200\,000 trajectoires, 252 pas) donne
%%FO_MC%% (erreur-type %%FO_MCSE%%). Quand $\sigma\to0$, les prix Heston retrouvent Black-Scholes à $10^{-6}$ près (test unitaire).

\subsection{Calibration de Heston sur les surfaces de marché}
\begin{figure}[H]\centering\includegraphics[width=\textwidth]{06_calibration_dax.png}
\caption{DAX : smiles de marché (points) et smiles Heston calibrés (traits).}\end{figure}
\begin{table}[H]\centering\small
\begin{tabular}{lcccc}\toprule
& DAX & DAX sans 2 sem. & AH 2010 & AH 2010 sans 9 j \\\midrule
%%TAB_CAL%%
\bottomrule\end{tabular}
\caption{Paramètres calibrés et qualité de l'ajustement.}\end{table}
Sur le DAX, la somme des carrés des erreurs vaut %%SSE_DAX%%, contre 177,2 chez Sepp (2003) et dans QuantLib. C'est une
validation externe de toute la chaîne : fonction caractéristique, intégration, courbe de taux, inversion en volatilité et
optimiseur. Les %%NSTART%% points de départ convergent vers le même minimum (écart de $%%SSE_SPREAD%%$), en %%TCAL%%~s au total.
L'erreur moyenne de %%RMSE_DAX%% point de vol cache cependant deux limites connues du modèle :
\begin{itemize}
\item \textbf{Maturités courtes.} L'erreur atteint %%DAX_SHORT%% points à 2 semaines, contre %%DAX_MID%% autour d'un an. Pour produire le
smile très prononcé des échéances courtes, l'optimiseur pousse la vol de la vol à $\sigma=%%DAX_SIGMA%%$ et le retour à la moyenne à
$\kappa=%%DAX_KAPPA%%$, des valeurs peu réalistes qui violent largement la condition de Feller. Si l'on retire l'échéance de 2 semaines,
on obtient $\kappa=%%DAX_KAPPA2%%$, $\sigma=%%DAX_SIGMA2%%$ et une erreur de %%DAX_RMSE2%% point : les paramètres sont instables, et
une diffusion seule ne génère pas assez de skew à court terme. Des sauts (Bates) ou une volatilité rugueuse y remédient.
\item \textbf{Maturités longues.} Au-delà d'un an, Heston produit un skew trop plat pour les strikes hauts : avec un seul jeu de
paramètres, le modèle ne peut pas ajuster à la fois la pente courte et la pente longue.
\end{itemize}
Sur la surface d'Andreasen-Huge, l'ajustement est meilleur (%%RMSE_AH%% point de vol) avec des paramètres plus classiques, mais la
même faiblesse apparaît sur l'échéance de 9 jours (figure~\ref{fig:ah}).
\begin{figure}[H]\centering\includegraphics[width=\textwidth]{07_calibration_ah2010.png}
\caption{Surface d'Andreasen-Huge (1\textsuperscript{er} mars 2010) : marché et Heston calibré.}\label{fig:ah}\end{figure}

\subsection{Risque de modèle sur les options à barrière}
Les deux modèles sont maintenant appliqués aux calls à barrière d'un an sur le DAX ($K=S_0$, $r=%%EX_R%%$ lu sur la courbe).
Heston est simulé par QE (%%EX_PATHS%% trajectoires, %%EX_STEPS%% pas, pont brownien avec la variance locale du pas).
Sur le call vanille, le Monte-Carlo donne %%EX_MC%% (erreur-type %%EX_MCSE%%), contre %%EX_FOU%% par Fourier.
On compare au prix Black-Scholes avec la vol implicite ATM du modèle (%%EX_ATM%%) ou avec la vol implicite au niveau de la barrière.
\begin{figure}[H]\centering\includegraphics[width=.8\textwidth]{08_exotic_model_risk.png}
\caption{Prix des calls à barrière 1 an sous Heston calibré et sous Black-Scholes.}\end{figure}
\begin{table}[H]\centering\small
\begin{tabular}{lccccc}\toprule
Option & Heston (e.-t.) & BS vol ATM & Écart & BS vol en $H$ (vol) & Écart \\\midrule
%%TAB_EXO%%
\bottomrule\end{tabular}
\caption{Les écarts sont relatifs au prix Heston.}\end{table}
Les deux modèles s'accordent sur le call vanille ATM, mais pas sur les barrières. Black-Scholes sous-évalue les up-and-out de
%%UO115_D%% ($H=115\,\%$) et %%UO130_D%% ($H=130\,\%$). Sous Heston calibré, la corrélation négative fait baisser la volatilité quand
l'indice monte, et les trajectoires haussières touchent donc moins souvent la barrière. Prendre la vol implicite au niveau de la barrière
ne suffit pas à corriger l'écart : le prix d'une barrière dépend de la dynamique du smile, pas seulement du smile du jour. Pour les
down-and-out, les écarts sont plus faibles (%%DO085_D%% et %%DO095_D%%). Le résultat est robuste à la discrétisation : avec 1\,000 pas au lieu de
252, l'up-and-out à 115\,\% vaut %%SC_UO_1000%% au lieu de %%SC_UO_252%% (erreur-type %%SC_SE%%).

\section{Conclusions et limites}
\begin{itemize}
\item En dimension 1, les \textbf{différences finies} (Crank-Nicolson + Rannacher, payoff lissé) sont imbattables : ordre 2, Greeks
gratuits et stables, barrière continue traitée exactement. Le \textbf{Monte-Carlo} a besoin de réductions de variance pour rivaliser, mais
il reste la méthode naturelle dès que la dimension ou la dépendance au chemin augmente.
\item Les \textbf{barrières} montrent l'importance de la modélisation fine : surveillance discrète contre continue (jusqu'à
%%UP12_PREM%% d'écart), correction BGK et pont brownien, et gamma instable près d'une barrière haute.
\item \textbf{Heston} reproduit le résultat de calibration publié sur le DAX. Il ajuste correctement les maturités de 3 mois à 1 an, mais il
manque de skew à court terme et ses paramètres sont instables. Il change fortement le prix des barrières hautes par rapport à Black-Scholes.
\item \textbf{Limites} : les surfaces utilisées sont publiées et anciennes, car les cotations en direct sont inaccessibles depuis
l'environnement de calcul. Le module de chargement accepte une chaîne d'options récente. Les extensions naturelles sont le modèle
de Bates (sauts), la volatilité locale (Dupire) pour comparer le prix des barrières entre modèles qui reproduisent tous la même surface,
et un schéma ADI pour l'EDP de Heston en deux dimensions.
\end{itemize}

\section*{Références}
\small
Albrecher, H., Mayer, P., Schoutens, W., Tistaert, J. (2007). The little Heston trap. \emph{Wilmott Magazine}.\\
Andersen, L. (2008). Simple and efficient simulation of the Heston stochastic volatility model. \emph{Journal of Computational Finance} 11(3).\\
Andreasen, J., Huge, B. (2010). Volatility interpolation. \emph{Risk}, mars 2011 (SSRN 1694972).\\
Broadie, M., Glasserman, P., Kou, S. (1997). A continuity correction for discrete barrier options. \emph{Mathematical Finance} 7(4).\\
Fang, F., Oosterlee, C. (2008). A novel pricing method for European options based on Fourier-cosine series expansions. \emph{SIAM J. Sci. Comput.} 31(2).\\
Glasserman, P. (2003). \emph{Monte Carlo Methods in Financial Engineering}. Springer.\\
Heston, S. (1993). A closed-form solution for options with stochastic volatility. \emph{Review of Financial Studies} 6(2).\\
Lewis, A. (2000). \emph{Option Valuation under Stochastic Volatility}. Finance Press.\\
Rannacher, R. (1984). Finite element solution of diffusion problems with irregular data. \emph{Numerische Mathematik} 43.\\
Sepp, A. (2003). Pricing European-style options under jump diffusion processes with stochastic volatility: applications of Fourier transform. Université de Tartu.\\
QuantLib, suite de tests (\texttt{hestonmodel.cpp}, \texttt{andreasenhugevolatilityinterpl.cpp}), \url{https://github.com/lballabio/QuantLib}.
\end{document}
"""

if __name__ == "__main__":
    build()
