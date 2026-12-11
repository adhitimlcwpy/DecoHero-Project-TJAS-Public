"""
Stochastic detuning delta(t), in rad/us, drawn from a prescribed power
spectral density.  The qubit couples to it as (1/2) delta(t) sigma_z,
which is the standard model of dephasing noise in superconducting
qubits i think that was [Cywinski 2008].

Normalisation note :)))

Each realization is scaled by a constant estimated once across an
ENSEMBLE, not standardised individually.  Standardising a single
realization subtracts its own mean, and for 1/f noise that mean is the
dominant low-frequency component which is the part that dynamical
decoupling exists to refocus.  Removing it makes every sequence look
equally good, which is a serious modelling error.

"""

import numpy as np
from . import config

_NORM_CACHE = {}


def _amplitude_spectrum(n, dt, kind, alpha=1.0, fc=config.LORENTZIAN_FC):
    #sqrt(S(f)) on the rfft grid; the DC bin keeps finite weight.
    freqs = np.fft.rfftfreq(n, d=dt)
    if kind == "power_law":
        f = freqs.copy()
        f[0] = freqs[1] if len(freqs) > 1 else 1.0
        return 1.0 / f ** (alpha / 2.0)
    if kind == "lorentzian":
        return np.sqrt(1.0 / (1.0 + (freqs / (fc + 1e-12)) ** 2))
    raise ValueError(kind)


def _ensemble_norm(n, dt, kind, alpha, fc, batch=256):
    key = (n, round(float(dt), 12), kind, alpha, fc)
    if key not in _NORM_CACHE:
        amp = _amplitude_spectrum(n, dt, kind, alpha, fc)
        rng = np.random.default_rng(12345)
        acc = []
        for _ in range(batch):
            ph = rng.normal(size=amp.shape) + 1j * rng.normal(size=amp.shape)
            acc.append(np.fft.irfft(amp * ph, n=n))
        _NORM_CACHE[key] = float(np.std(np.concatenate(acc)))
    return _NORM_CACHE[key]


def _spectral_realization(n, dt, kind, rng, alpha=1.0, fc=config.LORENTZIAN_FC):
    amp = _amplitude_spectrum(n, dt, kind, alpha, fc)
    ph = rng.normal(size=amp.shape) + 1j * rng.normal(size=amp.shape)
    x = np.fft.irfft(amp * ph, n=n)
    return x / _ensemble_norm(n, dt, kind, alpha, fc)


def sample(t, noise_type, sigma, rng):
    #One realization of delta(t) on grid t, with ensemble std = sigma.
    n = len(t)
    dt = float(t[1] - t[0])
    if noise_type == "quasistatic":
        return np.full(n, rng.normal(0.0, sigma))
    if noise_type in ("white", "gaussian"):
        return rng.normal(0.0, sigma, size=n)
    if noise_type == "1/f":
        return sigma * _spectral_realization(n, dt, "power_law", rng, alpha=1.0)
    if noise_type == "1/f2":
        return sigma * _spectral_realization(n, dt, "power_law", rng, alpha=2.0)
    if noise_type == "lorentzian":
        return sigma * _spectral_realization(n, dt, "lorentzian", rng)
    raise ValueError(f"unknown noise type {noise_type!r}")


def measured_psd(t, noise_type, sigma, n_realizations=128, seed=7):
    #Ensemble-averaged periodogram, for the PSD figure.
    rng = np.random.default_rng(seed)
    dt = float(t[1] - t[0])
    acc = None
    for _ in range(n_realizations):
        x = sample(t, noise_type, sigma, rng)
        p = np.abs(np.fft.rfft(x)) ** 2
        acc = p if acc is None else acc + p
    return np.fft.rfftfreq(len(t), d=dt), acc / n_realizations
