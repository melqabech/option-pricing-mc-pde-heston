"""Chargement des surfaces de volatilité implicite de marché.

Deux jeux de données publiés (voir data/README.md) :
- DAX : surface de Sepp (2003), 13 strikes x 8 maturités, spot 4 468,17, courbe zéro
  coupon fournie, indice de performance donc sans dividende ;
- AH2010 : surface d'indice actions de l'article d'Andreasen et Huge (2010),
  1er mars 2010, spot 2 772,7, taux et dividendes nuls dans la donnée publiée.

Un fichier personnel peut être ajouté via `load_generic` (colonnes maturity_years,
strike, implied_vol, et spot / taux / dividende passés en argument).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import black_scholes as bs
from . import config as C


@dataclass
class Surface:
    name: str
    label: str
    spot: float
    quotes: pd.DataFrame      # colonnes T, K, iv, r, q, F, kind, price, vega
    source: str


def _finish(name, label, spot, df, source):
    df = df.copy()
    df["F"] = spot * np.exp((df.r - df.q) * df["T"])
    # options hors de la monnaie : put si K < F, call sinon (prix bien conditionnés)
    df["kind"] = np.where(df.K < df.F, "put", "call")
    df["price"] = [bs.price(spot, k, t, r, q, s, kd)
                   for k, t, r, q, s, kd in zip(df.K, df["T"], df.r, df.q, df.iv, df.kind)]
    df["vega"] = bs.greeks(spot, df.K.values, df["T"].values, df.r.values, df.q.values,
                           df.iv.values)["vega"]
    df["moneyness"] = df.K / spot
    return Surface(name, label, spot, df.reset_index(drop=True), source)


def load_dax() -> Surface:
    raw = pd.read_csv(C.DATA_RAW / "dax_vol_surface.csv")
    zc = pd.read_csv(C.DATA_RAW / "dax_zero_curve.csv")
    # maturités arrondies à la semaine comme dans le test QuantLib (Actual/365)
    weeks = ((raw.maturity_days + 3) // 7).astype(int)
    days = weeks * 7
    df = pd.DataFrame({
        "T": days / 365.0,
        "K": raw.strike.astype(float),
        "iv": raw.implied_vol,
        "r": np.interp(days, zc.maturity_days, zc.zero_rate),
        "q": 0.0,
        "days_quoted": raw.maturity_days,
    })
    return _finish("DAX", "DAX (Sepp, 2003)", 4468.17, df,
                   "Sepp (2003), repris dans la suite de tests de QuantLib")


def load_ah2010() -> Surface:
    raw = pd.read_csv(C.DATA_RAW / "ah2010_vol_surface.csv")
    spot = 2772.7
    df = pd.DataFrame({"T": raw.maturity_years, "K": raw.moneyness * spot,
                       "iv": raw.implied_vol, "r": 0.0, "q": 0.0})
    return _finish("AH2010", "Indice actions, 01/03/2010 (Andreasen-Huge)", spot, df,
                   "Andreasen et Huge (2010), repris dans la suite de tests de QuantLib")


def load_generic(path, spot, r=0.0, q=0.0, name="custom") -> Surface:
    raw = pd.read_csv(path)
    df = pd.DataFrame({"T": raw.maturity_years, "K": raw.strike, "iv": raw.implied_vol,
                       "r": r, "q": q})
    return _finish(name, name, spot, df, str(path))


def zero_rate_dax(T: float) -> float:
    zc = pd.read_csv(C.DATA_RAW / "dax_zero_curve.csv")
    return float(np.interp(T * 365, zc.maturity_days, zc.zero_rate))
