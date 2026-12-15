"""Chemins, paramètres de référence, graines et couleurs du projet."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_RAW = ROOT / "data" / "raw"
DATA_PROC = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIG_DIR = REPORTS / "figures"
TAB_DIR = REPORTS / "tables"
RESULTS = REPORTS / "results.json"

for d in (DATA_PROC, FIG_DIR, TAB_DIR):
    d.mkdir(parents=True, exist_ok=True)

SEED = 20261214

# Cas de référence pour les comparaisons de méthodes numériques
BASE = dict(S0=100.0, K=100.0, T=1.0, r=0.03, q=0.0, sigma=0.20)
BARRIER_DOWN = 85.0     # call down-and-out, H < K
BARRIER_UP = 130.0      # call up-and-out,  H > K

# Monte-Carlo
MC_SIZES = [1_024, 4_096, 16_384, 65_536, 262_144]   # puissances de 2 (Sobol)
MC_REPS = 40            # répétitions indépendantes pour mesurer l'erreur réelle
MC_BARRIER_STEPS = [12, 52, 252, 1000]

# Différences finies
PDE_GRIDS = [(50, 25), (100, 50), (200, 100), (400, 200), (800, 400), (1600, 800)]

# Heston : point de départ de la calibration (celui du test QuantLib)
HESTON_START = dict(v0=0.1, kappa=1.0, theta=0.1, sigma=0.5, rho=-0.5)
HESTON_MC_PATHS = 200_000
HESTON_MC_STEPS_PER_YEAR = 252

TEXT = "#191919"
TEXT_2 = "#666666"
GRID = "#e6e6e6"
COLORS = {
    "bs": "#191919", "mc": "#257de0", "mc_anti": "#00b894", "mc_cv": "#f47230",
    "mc_both": "#6a4ce2", "qmc": "#ec4647", "pde": "#f47230", "heston": "#257de0",
    "market": "#191919", "cn": "#257de0", "rannacher": "#f47230", "implicit": "#00b894",
}
