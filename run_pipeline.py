"""Exécute tout le projet et écrit reports/results.json, figures/ et tables/.

Usage : python run_pipeline.py          (≈ 2-3 min sur 4 cœurs)
        python -m src.report            (rapport PDF, nécessite pdflatex)
"""
import json
import time

import numpy as np

from src import config as C
from src import experiments as E


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, float) and np.isnan(o):
        return None
    return o


def main():
    t0 = time.perf_counter()
    R = {"base_case": C.BASE}
    steps = [
        ("mc", E.mc_convergence),
        ("pde", E.pde_convergence),
        ("greeks", E.greeks_comparison),
        ("barriers", E.barriers),
        ("heston_validation", E.heston_validation),
        ("calibration", E.calibrations),
    ]
    for key, fn in steps:
        t = time.perf_counter()
        R[key] = fn()
        print(f"[{time.perf_counter() - t0:6.1f}s] {key} ({time.perf_counter() - t:.1f}s)")
    R["cost"] = E.cost_for_accuracy(R["mc"], R["pde"])
    R["exotics"] = E.exotic_model_risk(R["calibration"]["DAX"]["params"])
    print(f"[{time.perf_counter() - t0:6.1f}s] exotics")
    R["runtime_seconds"] = time.perf_counter() - t0
    C.RESULTS.write_text(json.dumps(_clean(R), indent=2, ensure_ascii=False))
    cal = R["calibration"]["DAX"]
    print(f"\nDAX : SSE = {cal['sse_volpts2']:.1f} (Sepp : 177,2), RMSE = {cal['rmse_volpts']:.2f} pt de vol")
    print(f"Résultats : {C.RESULTS}")


if __name__ == "__main__":
    main()
