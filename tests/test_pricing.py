"""Tests unitaires : chaque méthode numérique doit retrouver une référence connue."""
import numpy as np
import pytest

from src import black_scholes as bs
from src import calibration as cal
from src import data_loading as dl
from src import finite_differences as fd
from src import heston
from src import monte_carlo as mc

P = dict(S0=100.0, K=100.0, T=1.0, r=0.03, q=0.01, sigma=0.2)
ARGS = (P["S0"], P["K"], P["T"], P["r"], P["q"], P["sigma"])
REF = bs.price(*ARGS)


# ------------------------------------------------------------- Black-Scholes
def test_put_call_parity():
    c, p = bs.price(*ARGS, "call"), bs.price(*ARGS, "put")
    assert c - p == pytest.approx(P["S0"] * np.exp(-P["q"]) - P["K"] * np.exp(-P["r"]), abs=1e-12)


def test_hull_textbook_value():
    # Hull, exemple 15.6 : S=42, K=40, r=10 %, sigma=20 %, T=0,5 -> c = 4,76 ; p = 0,81
    assert bs.price(42, 40, 0.5, 0.1, 0, 0.2) == pytest.approx(4.76, abs=5e-3)
    assert bs.price(42, 40, 0.5, 0.1, 0, 0.2, "put") == pytest.approx(0.81, abs=5e-3)


def test_greeks_match_finite_differences():
    g = bs.greeks(*ARGS)
    h = 1e-4
    S, K, T, r, q, s = ARGS
    assert g["delta"] == pytest.approx((bs.price(S + h, K, T, r, q, s) - bs.price(S - h, K, T, r, q, s)) / (2 * h), rel=1e-7)
    assert g["gamma"] == pytest.approx((bs.price(S + 1e-2, K, T, r, q, s) - 2 * REF + bs.price(S - 1e-2, K, T, r, q, s)) / 1e-4, rel=1e-5)
    assert g["vega"] == pytest.approx((bs.price(S, K, T, r, q, s + h) - bs.price(S, K, T, r, q, s - h)) / (2 * h), rel=1e-7)
    assert g["theta"] == pytest.approx(-(bs.price(S, K, T + h, r, q, s) - bs.price(S, K, T - h, r, q, s)) / (2 * h), rel=1e-6)


@pytest.mark.parametrize("K,T,sig", [(60, 0.1, 0.5), (100, 1, 0.2), (150, 3, 0.35), (100, 0.02, 0.8)])
def test_implied_vol_roundtrip(K, T, sig):
    for kind in ("call", "put"):
        p = bs.price(100, K, T, 0.02, 0.0, sig, kind)
        assert bs.implied_vol(p, 100, K, T, 0.02, 0.0, kind) == pytest.approx(sig, abs=1e-7)


def test_barrier_limits():
    assert bs.down_and_out_call(100, 100, 1e-6, 1, .03, 0, .2) == pytest.approx(bs.price(100, 100, 1, .03, 0, .2))
    assert bs.up_and_out_call(100, 100, 1e6, 1, .03, 0, .2) == pytest.approx(bs.price(100, 100, 1, .03, 0, .2))
    # parité in/out : prix knock-out compris entre 0 et le vanille
    v = bs.price(100, 100, 1, .03, 0, .2)
    assert 0 < bs.down_and_out_call(100, 100, 90, 1, .03, 0, .2) < v
    assert 0 < bs.up_and_out_call(100, 100, 120, 1, .03, 0, .2) < v


# ---------------------------------------------------------------- Monte-Carlo
@pytest.mark.parametrize("method", ["plain", "antithetic", "control", "antithetic+control", "qmc"])
def test_mc_european_within_4_se(method):
    r = mc.european(**P, n=2**16, method=method, rng=42)
    assert abs(r.price - REF) < 4 * r.stderr + 1e-6


def test_variance_reduction_reduces_stderr():
    plain = mc.european(**P, n=2**16, method="plain", rng=1).stderr
    both = mc.european(**P, n=2**16, method="antithetic+control", rng=1).stderr
    assert both < plain / 3


def test_mc_greeks_unbiased():
    g = bs.greeks(*ARGS)
    m = mc.greeks_european(**P, n=400_000, rng=7)
    for est, d in m.items():
        for k, (v, se) in d.items():
            tol = 4 * se + (2e-3 * abs(g[k]) if est == "finite_diff_crn" else 0)  # biais O(h^2)
            assert abs(v - g[k]) < tol, (est, k, v, g[k], se)


def test_mc_barrier_bridge_matches_continuous_formula():
    exact = bs.down_and_out_call(100, 100, 85, 1, .03, .01, .2)
    r = mc.barrier_call(**P, H=85, n_paths=100_000, n_steps=50, direction="down", bridge=True, rng=3)
    assert abs(r.price - exact) < 4 * r.stderr


# ------------------------------------------------------- Différences finies
def test_pde_matches_black_scholes():
    r = fd.solve(**P, nx=800, nt=400)
    g = bs.greeks(*ARGS)
    assert r.price == pytest.approx(REF, abs=1e-4)
    assert r.delta == pytest.approx(g["delta"], abs=1e-5)
    assert r.gamma == pytest.approx(g["gamma"], abs=1e-6)
    assert r.theta == pytest.approx(g["theta"], abs=1e-3)


def test_pde_second_order():
    e1 = abs(fd.solve(**P, nx=200, nt=100).price - REF)
    e2 = abs(fd.solve(**P, nx=400, nt=200).price - REF)
    assert 3.3 < e1 / e2 < 4.8


@pytest.mark.parametrize("d,K,H", [("down", 100.0, 85.0), ("down", 90.0, 95.0), ("up", 100.0, 130.0)])
def test_pde_barrier_matches_closed_form(d, K, H):
    f = bs.down_and_out_call if d == "down" else bs.up_and_out_call
    exact = f(P["S0"], K, H, P["T"], P["r"], P["q"], P["sigma"])
    assert fd.solve(**dict(P, K=K), nx=1600, nt=800, barrier=(d, H)).price == pytest.approx(exact, abs=2e-4)


def test_rannacher_removes_gamma_oscillations():
    p = dict(P, T=0.25)
    g = bs.greeks(100, 100, .25, .03, .01, .2)["gamma"]
    cn = fd.solve(**p, nx=400, nt=10, scheme="cn", smooth=False).gamma
    ra = fd.solve(**p, nx=400, nt=10, scheme="rannacher", smooth=False).gamma
    assert abs(ra - g) < 1e-3 < abs(cn - g)


# --------------------------------------------------------------------- Heston
FO = dict(v0=0.0175, kappa=1.5768, theta=0.0398, sigma=0.5751, rho=-0.5711)


def test_heston_fang_oosterlee_reference():
    # Fang et Oosterlee (2008), valeur de référence 5,785155450
    assert heston.call_price(100, 100, 1, 0, 0, FO)[0] == pytest.approx(5.785155450, abs=1e-7)
    assert heston.call_price_quad(100, 100, 1, 0, 0, FO) == pytest.approx(5.785155450, abs=1e-7)


def test_heston_reduces_to_black_scholes():
    p = dict(v0=0.04, kappa=2.0, theta=0.04, sigma=1e-4, rho=0.0)
    K = np.array([70, 90, 100, 110, 140.0])
    np.testing.assert_allclose(heston.call_price(100, K, 1.5, .03, .01, p),
                               bs.price(100, K, 1.5, .03, .01, .2), atol=1e-6)


def test_heston_gauss_legendre_vs_quad():
    p = dict(v0=0.1, kappa=1.0, theta=0.1, sigma=0.5, rho=-0.5)
    for T in (0.03, 0.5, 5.0):
        for K in (70.0, 100.0, 130.0):
            assert heston.call_price(100, K, T, .03, 0, p)[0] == pytest.approx(
                heston.call_price_quad(100, K, T, .03, 0, p), abs=1e-6)


def test_heston_mc_qe_matches_fourier():
    res = mc.heston_mc(100, 1.0, 0.0, 0.0, FO, {"c": lambda s: np.maximum(s - 100, 0)},
                       100_000, 100, rng=11)["c"]
    assert abs(res.price - 5.785155450) < 4 * res.stderr


def test_heston_mc_barrier_reduces_to_black_scholes():
    p = dict(v0=0.04, kappa=2.0, theta=0.04, sigma=1e-3, rho=0.0)
    res = mc.heston_mc(100, 1.0, .03, 0, p, {}, 100_000, 100, rng=5,
                       barrier={"uo": (130.0, "up", 100.0)})["uo"]
    exact = bs.up_and_out_call(100, 100, 130, 1, .03, 0, .2)
    assert abs(res.price - exact) < 4 * res.stderr


# --------------------------------------------------------------- Calibration
def test_calibration_recovers_synthetic_parameters():
    true = dict(v0=0.05, kappa=2.0, theta=0.06, sigma=0.6, rho=-0.7)
    base = dl.load_ah2010()
    q = base.quotes[(base.quotes["T"] > 0.2) & (base.quotes["T"] < 4)].reset_index(drop=True)
    s = dl.Surface("synth", "synth", base.spot, q, "synthétique")
    s.quotes["iv"] = 0.25                       # point de départ de Newton
    prices = cal.model_prices(s, true)
    s.quotes["iv"] = cal.implied_vols_newton(s, prices, n_iter=30)
    r = cal.calibrate(s, [[0.1, 1.0, 0.1, 0.5, -0.5]])
    assert r["rmse_volpts"] < 1e-3
    for k, v in true.items():
        assert r["params"][k] == pytest.approx(v, rel=2e-2)


def test_dax_calibration_reproduces_sepp():
    # Sepp (2003) / test QuantLib : SSE des écarts de vol implicite (en points) = 177,2
    r = cal.calibrate(dl.load_dax(), [[0.1, 1.0, 0.1, 0.5, -0.5]])
    assert r["sse_volpts2"] == pytest.approx(177.2, abs=1.0)
