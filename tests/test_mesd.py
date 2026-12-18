"""MESD against the reference values printed in the authors' toolbox demo (exporl/mesd-toolbox, doc/mesd_demo.ipynb)."""
import numpy as np
import pytest

from src.evaluate import decide, mesd

TAU = [1, 5, 10, 20, 30, 60]
P = [0.53, 0.61, 0.69, 0.76, 0.84, 0.90]


def test_demo_default():
    m, n, t, p, capped = mesd(TAU, P)
    assert m == pytest.approx(49.52860783427647, rel=1e-9)
    assert n == 5 and t == pytest.approx(9.504504504504505) and not capped


def test_demo_nmin10():
    m, n, t, p, _ = mesd(TAU, P, n_min=10)
    assert m == pytest.approx(74.88432822327886, rel=1e-9) and n == 10


def test_demo_p085_c07():
    m, n, *_ = mesd(TAU, P, n_min=10, p0=0.85, c=0.7)
    assert m == pytest.approx(106.11963738695611, rel=1e-9) and n == 11


def test_undefined_is_capped():
    m, *_, capped = mesd([1, 2, 5], [0.5, 0.49, 0.52], cap=200.0)
    assert capped and m == 200.0


def test_decide_picks_matching_envelope():
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((2, 4, 320))
    choice, _ = decide(a + 0.1 * rng.standard_normal(a.shape), np.stack([b, a], axis=1))
    assert (choice == 1).all()
