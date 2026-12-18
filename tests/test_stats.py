import numpy as np

from src import stats as S


def test_holm_known():
    adj = S.holm({"a": 0.01, "b": 0.04, "c": 0.03})
    assert np.isclose(adj["a"], 0.03) and np.isclose(adj["c"], 0.06) and np.isclose(adj["b"], 0.06)


def test_rank_biserial_extremes():
    assert S.rank_biserial(np.array([1, 2, 3.0])) == 1.0
    assert S.rank_biserial(np.array([-1, -2, -3.0])) == -1.0


def test_sensitivity_table_matches_protocol():
    # PROTOCOL.md 2 sensitivity: dz 0.38 (n=44, one-sided), 0.78 (n=15), 0.68 (n=19), 0.85 (n=13), 0.94 (n=11)
    assert round(S.min_detectable_dz(44, sided=1), 2) == 0.38
    assert round(S.min_detectable_dz(15), 2) == 0.78
    assert round(S.min_detectable_dz(19), 2) == 0.68
    assert round(S.min_detectable_dz(13), 2) == 0.85
    assert round(S.min_detectable_dz(11), 2) == 0.94


def test_primary_detects_clear_effect():
    rng = np.random.default_rng(1)
    b2 = rng.uniform(20, 60, 44)
    r = S.primary(b2 - 5 - rng.uniform(0, 2, 44), b2)
    assert r["p"] < 1e-6 and r["r_rb"] == 1.0


def test_tost_equivalent_and_not():
    rng = np.random.default_rng(2)
    assert S.tost(rng.normal(0, 0.01, 30), 0.05)["p"] < 0.05
    assert S.tost(rng.normal(0.2, 0.01, 30), 0.05)["p"] > 0.05


def test_null_check():
    assert S.null_check(np.array([50, 52, 48]), np.array([100, 100, 100]))["pass"]
    assert not S.null_check(np.array([90, 50]), np.array([100, 100]))["pass"]
