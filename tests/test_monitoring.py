import numpy as np

from wbd.monitoring.monitor import control_band, ece, psi, psi_cat, psi_status


def test_psi_zero_for_same_distribution():
    rng = np.random.default_rng(0)
    x = rng.normal(size=5000)
    assert psi(x, x) < 1e-9
    assert psi_cat(list("aabbc"), list("aabbc")) < 1e-9


def test_psi_detects_shift():
    rng = np.random.default_rng(0)
    ref, cur = rng.normal(size=5000), rng.normal(1.0, 1, size=5000)
    assert psi_status(psi(ref, cur)) == "act"
    assert psi_status(psi(ref, rng.normal(size=5000))) == "stable"


def test_psi_cat_new_category_does_not_crash():
    assert psi_cat(["a"] * 90 + ["b"] * 10, ["a"] * 50 + ["c"] * 50) > 0.25


def test_control_band_shrinks_with_n():
    lo1, hi1 = control_band(0.26, 100)
    lo2, hi2 = control_band(0.26, 10000)
    assert lo1 < lo2 < 0.26 < hi2 < hi1


def test_ece_perfect_and_biased():
    rng = np.random.default_rng(1)
    p = rng.uniform(0.1, 0.9, 20000)
    y = rng.uniform(size=p.size) < p
    assert ece(y, p) < 0.02
    assert ece(y, np.clip(p - 0.2, 0, 1)) > 0.15
