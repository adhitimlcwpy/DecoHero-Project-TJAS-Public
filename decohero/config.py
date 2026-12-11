"""
Every physical number used by the simulation, with its origin.

Device parameters are read from IBM backend snapshot
(FakeManilaV2, a calibration record of the retired ibmq_manila
processor shipped with qiskit-ibm-runtime), so that T1, T2 and the
qubit frequency are measured values rather than made up. If the
package is unavailable the same values are used as literals and a
warning is printed, so results remains reproducible cause thats the point hereee. 

"""

import warnings
import numpy as np

# Device parameters (provenance: IBM backend snapshot)

DEVICE_NAME = "FakeManilaV2 (ibmq_manila calibration snapshot)"
DEVICE_QUBIT = 0

_FALLBACK = {"T1_US": 131.5, "T2_US": 102.2, "FREQ_GHZ": 4.9624, "DT_NS": 0.2222}

try:
    from qiskit_ibm_runtime.fake_provider import FakeManilaV2
    _props = FakeManilaV2().target.qubit_properties[DEVICE_QUBIT]
    T1_US = float(_props.t1) * 1e6
    T2_US = float(_props.t2) * 1e6
    QUBIT_FREQ_GHZ = float(_props.frequency) / 1e9
    DEVICE_DT_NS = float(FakeManilaV2().target.dt) * 1e9
    DEVICE_SOURCE = "qiskit-ibm-runtime fake_provider"
except Exception:                                    # pragma: no cover
    warnings.warn("qiskit-ibm-runtime unavailable; using literal device values")
    T1_US = _FALLBACK["T1_US"]
    T2_US = _FALLBACK["T2_US"]
    QUBIT_FREQ_GHZ = _FALLBACK["FREQ_GHZ"]
    DEVICE_DT_NS = _FALLBACK["DT_NS"]
    DEVICE_SOURCE = "literal fallback"

# Transmon anharmonicity, typical value.  Used only by DRAG; a two-level
# model has no |2> state, so DRAG cannot show its intended benefit here.
ANHARMONICITY = -2 * np.pi * 0.34 * 1e3          # rad/us  (-340 MHz)

# Maximum drive amplitude the control electronics can deliver.
# 2*pi*30 MHz is a conservative transmon single-qubit Rabi ceiling.
MAX_RABI = 2 * np.pi * 30.0                      # rad/us


# Simulation window

TOTAL_US = 10.0            # memory window; comparable to device T2*
SAMPLE_RATE = 150.0        # control samples per us -> dt = 6.67 ns
OUTPUT_POINTS = 201        # times at which the state is recorded

PI_WIDTH_US = 0.06         # Gaussian sigma of a pi pulse (60 ns)
MIN_SAMPLES_PER_WIDTH = 8  # grid resolution requirement for the bangs

# Amplitude of the stochastic detuning, in rad/us. Chosen so that the
# quasistatic free-induction decay time T2* = sqrt(2)/sigma is about
# 5 us, which is well inside the window and far shorter than the Markovian
# T2 above, which is what makes the non-Markovian component the thing
# worth refocusing.
NOISE_SIGMA = np.sqrt(2.0) / 5.0                 # 0.2828 rad/us

NOISE_TYPES = ["quasistatic", "1/f", "1/f2", "lorentzian", "white"]
LORENTZIAN_FC = 0.05                             # cycles/us, corner freq

SEED_BASE = 2026

# Solver settings.  The controls are piecewise constant, so a
# matrix-exponential propagator is EXACT for them and far faster than an
# adaptive Runge-Kutta stepper.  It is also safer because its an adaptive stepper
# chooses its own step sizes from local error estimates and will step
# straight over a 160 ns pi pulse inside a 10 us window, silently
# returning the identity.  MAX_DT bounds the propagator step.
SOLVER_METHOD = "scipy_expm"
MAX_DT_FACTOR = 1.0        # propagator step = MAX_DT_FACTOR * control dt


def summary():
    """Dictionary of the configuration, for the paper's methods table."""
    return {"device": DEVICE_NAME, "device_source": DEVICE_SOURCE,
            "qubit": DEVICE_QUBIT, "T1_us": T1_US, "T2_us": T2_US,
            "qubit_freq_GHz": QUBIT_FREQ_GHZ, "device_dt_ns": DEVICE_DT_NS,
            "anharmonicity_rad_per_us": ANHARMONICITY,
            "max_rabi_rad_per_us": MAX_RABI, "total_us": TOTAL_US,
            "sample_rate_per_us": SAMPLE_RATE, "output_points": OUTPUT_POINTS,
            "pi_width_us": PI_WIDTH_US, "noise_sigma_rad_per_us": NOISE_SIGMA,
            "predicted_quasistatic_T2star_us": float(np.sqrt(2) / NOISE_SIGMA),
            "seed_base": SEED_BASE, "solver_method": SOLVER_METHOD,
            "max_dt_factor": MAX_DT_FACTOR}


def time_grid(total_us=TOTAL_US, sample_rate=SAMPLE_RATE):
    """Control grid.  Raises if it cannot resolve a pi pulse -- an
    unresolved bang was one of the defects in the earlier code."""
    n = max(2, int(round(total_us * sample_rate)) + 1)
    t = np.linspace(0.0, total_us, n)
    dt = t[1] - t[0]
    if dt > PI_WIDTH_US / MIN_SAMPLES_PER_WIDTH:
        raise ValueError(
            f"dt = {dt*1e3:.2f} ns cannot resolve a pi pulse of width "
            f"{PI_WIDTH_US*1e3:.0f} ns; raise SAMPLE_RATE to at least "
            f"{MIN_SAMPLES_PER_WIDTH/PI_WIDTH_US:.0f} samples/us.")
    return t


def output_times(total_us=TOTAL_US, n=OUTPUT_POINTS):
    return np.linspace(0.0, total_us, n)
