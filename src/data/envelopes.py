"""Speech envelopes (PROTOCOL.md).

Gammatone filterbank, 19 ERB-spaced bands 50 Hz-5 kHz, magnitude with power-law compression
(exponent 0.6), summed over bands, anti-aliased and resampled to 64 Hz (Biesmans et al., 2017).
Uses scipy.signal.gammatone (4th-order IIR), so no extra dependency.
"""
from __future__ import annotations

import numpy as np
from scipy import signal

FS_OUT = 64
FS_WORK = 16000  # >2x the 5 kHz top band (8 kHz would put 5 kHz above Nyquist)
N_BANDS = 19
F_LO, F_HI = 50.0, 5000.0
POWER = 0.6


def erb_space(lo: float = F_LO, hi: float = F_HI, n: int = N_BANDS) -> np.ndarray:
    """Centre frequencies equally spaced on the ERB-rate scale (Glasberg & Moore, 1990)."""
    erb = lambda f: 21.4 * np.log10(1 + 0.00437 * f)  # noqa: E731
    inv = lambda e: (10 ** (e / 21.4) - 1) / 0.00437  # noqa: E731
    return inv(np.linspace(erb(lo), erb(hi), n))


def envelope(audio: np.ndarray, fs: int, fs_out: int = FS_OUT) -> np.ndarray:
    """audio: (n,) or (n, channels); channels are averaged first. Returns float32 (m,) at fs_out."""
    x = np.asarray(audio, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if fs != FS_WORK:
        g = np.gcd(int(fs), FS_WORK)
        x = signal.resample_poly(x, FS_WORK // g, int(fs) // g)
    env = np.zeros_like(x)
    for fc in erb_space():
        b, a = signal.gammatone(fc, "iir", fs=FS_WORK)
        env += np.abs(signal.lfilter(b, a, x)) ** POWER
    g = np.gcd(FS_WORK, fs_out)
    out = signal.resample_poly(env, fs_out // g, FS_WORK // g)  # polyphase FIR = anti-aliasing low-pass
    return out.astype(np.float32)


def resample_envelope(env: np.ndarray, fs: int, fs_out: int = FS_OUT) -> np.ndarray:
    """For dataset-provided envelopes (e.g. AV-GC-AAD at 128 Hz)."""
    g = np.gcd(int(fs), fs_out)
    return signal.resample_poly(np.asarray(env, dtype=np.float64), fs_out // g, int(fs) // g).astype(np.float32)
