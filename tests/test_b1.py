"""B1 recovers a known linear forward model on synthetic data."""
import numpy as np

from src.evaluate import decide
from src.models.b1_linear import BackwardDecoder, zscore_trial


MIX = np.random.default_rng(99).standard_normal(16)


def synth(rng, T=64 * 120, C=16, lag=6):
    att, comp = rng.standard_normal((2, T))
    att = np.convolve(att, np.ones(8) / 8, "same")
    comp = np.convolve(comp, np.ones(8) / 8, "same")
    mix = MIX[:C]
    eeg = np.outer(mix, np.roll(att, lag)) + 3.0 * rng.standard_normal((C, T))
    return zscore_trial(eeg), att, comp


def test_b1_decodes_synthetic_attention():
    rng = np.random.default_rng(0)
    dec = BackwardDecoder()
    for _ in range(6):
        e, a, _ = synth(rng)
        dec.accumulate(e, a)
    dec.fit(1.0)
    e, a, c = synth(rng)
    rec = dec.reconstruct(e)
    W = 64 * 5
    n = len(a) // W
    choice, _ = decide(rec[: n * W].reshape(n, W), np.stack([a[: n * W].reshape(n, W), c[: n * W].reshape(n, W)], 1))
    assert (choice == 0).mean() > 0.9
