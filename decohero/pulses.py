"""
Control waveforms.  Every generator returns (t, wx, wy, dz):

    wx, wy : drive quadratures, rad/us, entering as (1/2) w sigma_{x,y}
    dz: control detuning, rad/us, entering as (1/2) dz sigma_z

A rotation by angle theta about x requires integral(wx dt) = theta, so a
pi pulse carries area exactly pi. The bang amplitude is computed from
that condition rather than set by an arbitrary multiplier, which is what
makes the dynamical-decoupling sequences below genuine pi trains.

"""

import numpy as np
from . import config


def pi_amplitude(width=config.PI_WIDTH_US):
    """Peak Rabi rate of a Gaussian bang whose area is exactly pi."""
    return np.pi / (width * np.sqrt(2.0 * np.pi))


def _bang_train(t, centres, axes, width=config.PI_WIDTH_US):
    wx = np.zeros_like(t)
    wy = np.zeros_like(t)
    a = pi_amplitude(width)
    for c, ax in zip(centres, axes):
        b = a * np.exp(-0.5 * ((t - c) / width) ** 2)
        if ax == "x":
            wx += b
        else:
            wy += b
    return wx, wy


# null
def free_evolution(total_us, sample_rate):
    """No control.  The baseline every sequence must beat."""
    t = config.time_grid(total_us, sample_rate)
    z = np.zeros_like(t)
    return t, z.copy(), z.copy(), z.copy()


# dynamical decoupling
def spin_echo(total_us, sample_rate):
    t = config.time_grid(total_us, sample_rate)
    wx, wy = _bang_train(t, [total_us / 2.0], ["y"])
    return t, wx, wy, np.zeros_like(t)


def cpmg(total_us, sample_rate, n=4):
    t = config.time_grid(total_us, sample_rate)
    centres = [(2 * k - 1) * total_us / (2 * n) for k in range(1, n + 1)]
    wx, wy = _bang_train(t, centres, ["y"] * n)
    return t, wx, wy, np.zeros_like(t)


def xy4(total_us, sample_rate):
    t = config.time_grid(total_us, sample_rate)
    centres = [total_us * (i + 1) / 5.0 for i in range(4)]
    wx, wy = _bang_train(t, centres, ["x", "y", "x", "y"])
    return t, wx, wy, np.zeros_like(t)


def udd(total_us, sample_rate, n=8):
    """Uhrig timing: t_j = T sin^2(pi j / (2n+2))  [Lee 2008]."""
    t = config.time_grid(total_us, sample_rate)
    centres = [total_us * np.sin(np.pi * j / (2 * n + 2)) ** 2
               for j in range(1, n + 1)]
    wx, wy = _bang_train(t, centres, ["y"] * n)
    return t, wx, wy, np.zeros_like(t)


# gaussian envelope (gate) pulses
def gaussian(total_us, sample_rate, sigma_frac=0.18):
    t = config.time_grid(total_us, sample_rate)
    env = np.exp(-0.5 * ((t - total_us / 2.0) / (sigma_frac * total_us)) ** 2)
    wx = np.pi * env / (np.sum(env) * (t[1] - t[0]))      # area = pi
    return t, wx, np.zeros_like(t), np.zeros_like(t)


def square(total_us, sample_rate):
    t = config.time_grid(total_us, sample_rate)
    return t, np.full_like(t, np.pi / total_us), np.zeros_like(t), \
        np.zeros_like(t)


def drag(total_us, sample_rate, lam=0.5):
    """
    wy = -lam * d(wx)/dt / anharmonicity.

    DRAG suppresses leakage into |2>.  A strict two-level model has no
    |2>, so DRAG cannot demonstrate its intended advantage here.  It is
    retained as a control and this null result is a property of the
    model, not of the technique.
    
    """
    t, wx, _, _ = gaussian(total_us, sample_rate, sigma_frac=0.16)
    wy = -lam * np.gradient(wx, t[1] - t[0]) / config.ANHARMONICITY
    return t, wx, wy, np.zeros_like(t)


LIBRARY = {
    "Free evolution": free_evolution,
    "Spin Echo (Hahn)": spin_echo,
    "CPMG (n=4)": lambda T, sr: cpmg(T, sr, n=4),
    "XY-4": xy4,
    "UDD (8)": lambda T, sr: udd(T, sr, n=8),
    "Gaussian": gaussian,
    "Square": square,
    "DRAG": drag,
}


def features(t, wx, wy, dz):
    #Descriptors used for ranking and for synthesising a new pulse.
    dt = float(t[1] - t[0])
    env = np.sqrt(np.asarray(wx) ** 2 + np.asarray(wy) ** 2)
    power = np.abs(np.fft.rfft(env)) ** 2
    freqs = np.fft.rfftfreq(len(t), d=dt)
    centroid = float((freqs * power).sum() / (power.sum() + 1e-18))
    thr = 0.5 * env.max() if env.max() > 0 else np.inf
    above = env > thr
    n_bangs = int(np.sum(above[1:] & ~above[:-1])) + int(above[0])
    denom = np.sum(np.abs(wx)) + np.sum(np.abs(wy)) + 1e-18
    return {"max_amp": float(env.max()),
            "rms_amp": float(np.sqrt(np.mean(env ** 2))),
            "total_area": float(np.sum(env) * dt),
            "spectral_centroid": centroid,
            "num_bangs": n_bangs,
            "y_fraction": float(np.sum(np.abs(wy)) / denom)}
