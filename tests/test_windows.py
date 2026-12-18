"""Window generation (PROTOCOL.md) on one canonical DTU 2020 trial."""
from pathlib import Path

import numpy as np
import pytest

from src.data import windows as W

ROOT = Path(__file__).resolve().parents[1]
H5 = sorted((ROOT / "data" / "canonical" / "dtu2020").glob("sub-*/t*.h5"))
pytestmark = pytest.mark.skipif(not H5, reason="DTU 2020 canonical store not built")


def _trial(stream):
    p = H5[0]
    return W.load_trial("dtu2020", p.parent.name, p.stem, "S-full", stream)


@pytest.mark.parametrize("stream", ["fm", "base"])
def test_window_counts(stream):
    t = _trial(stream)
    for w in (1, 2, 5, 10, 20, 30):
        idx, excl = W.window_index([t], stream, w)
        assert len(idx) + sum(excl.values()) == t.n_sec // w


@pytest.mark.parametrize("stream", ["fm", "base"])
def test_batch_alignment_and_labels(stream):
    t = _trial(stream)
    fs = W.STREAMS[stream][1]
    idx, _ = W.window_index([t], stream, 5)
    x, c, y = W.batch([t], idx, stream, 5, np.random.default_rng(7))
    assert x.shape[-1] == 5 * fs and c.shape[-1] == 5 * W.ENV_FS
    for k, (i, s) in enumerate(idx):  # label points at the attended envelope
        assert np.array_equal(c[k, y[k]], t.ea[s:s + 5 * W.ENV_FS])
    assert 0 < y.mean() < 1


def test_train_offsets_on_envelope_grid():
    t = _trial("fm")
    idx = W.train_epoch_index([t], "fm", np.random.default_rng(1))
    assert idx and all(s * 200 % 64 == 0 for _, s in idx)  # whole fm samples: exact alignment
