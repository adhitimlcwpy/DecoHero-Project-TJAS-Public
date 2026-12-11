"""
Time evolution of a driven, dephasing two-level system.

Primary engine: Qiskit Dynamics (IBM).  The Lindblad equation solved is

    d(rho)/dt = -i [H(t), rho] + sum_k ( L_k rho L_k^dag - 1/2 {L_k^dag L_k, rho} )

    H(t) = 1/2 wx(t) sigma_x + 1/2 wy(t) sigma_y + 1/2 [dz(t) + delta_noise(t)] sigma_z

with L_1 = sqrt(1/T1) sigma_- and L_2 = sqrt(gamma_phi/2) sigma_z,
gamma_phi = 1/T2 - 1/(2 T1). 
Controls are supplied as DiscreteSignal objects, i.e. piecewise-constant samples, which is what an arbitrary
waveform generator physically emits.

A QuTiP implementation of the identical problem is provided for cross-validation. 
Agreement between two independently written solvers is the probably the best available check to see 
of this model is implemented
correctly.

"""

import numpy as np
from qiskit.quantum_info import DensityMatrix, Statevector
from qiskit_dynamics import Solver
from qiskit_dynamics.signals import DiscreteSignal

from . import config

SX = np.array([[0, 1], [1, 0]], dtype=complex)
SY = np.array([[0, -1j], [1j, 0]], dtype=complex)
SZ = np.array([[1, 0], [0, -1]], dtype=complex)
SM = np.array([[0, 1], [0, 0]], dtype=complex)

PLUS = np.array([1, 1], dtype=complex) / np.sqrt(2)
RHO_PLUS = np.outer(PLUS, PLUS.conj())


def collapse_operators(T1=None, T2=None):
    """Markovian relaxation and pure dephasing."""
    T1 = config.T1_US if T1 is None else T1
    T2 = config.T2_US if T2 is None else T2
    ops = []
    if T1 and np.isfinite(T1):
        ops.append(np.sqrt(1.0 / T1) * SM)
    gamma_phi = 1.0 / T2 - 1.0 / (2.0 * T1)
    if gamma_phi < -1e-12:
        raise ValueError("T2 > 2*T1 is unphysical")
    if gamma_phi > 0:
        ops.append(np.sqrt(gamma_phi / 2.0) * SZ)
    return ops


_SOLVERS = {}


def _solver(dissipative):
    """Solvers are expensive to build and stateless in the signals, so
    they are constructed once and reused."""
    key = bool(dissipative)
    if key not in _SOLVERS:
        _SOLVERS[key] = Solver(
            static_hamiltonian=np.zeros((2, 2), dtype=complex),
            hamiltonian_operators=[SX / 2, SY / 2, SZ / 2],
            static_dissipators=collapse_operators() if dissipative else None,
            vectorized=bool(dissipative),   # required by LMDE methods
        )
    return _SOLVERS[key]


def _signals(dt, wx, wy, dz):
    return [DiscreteSignal(dt=float(dt), samples=np.asarray(wx, float)),
            DiscreteSignal(dt=float(dt), samples=np.asarray(wy, float)),
            DiscreteSignal(dt=float(dt), samples=np.asarray(dz, float))]


def evolve(t, wx, wy, dz, t_eval=None, dissipative=True, max_dt=None):
    """Evolve |+> under the given controls.

    Uses a matrix-exponential propagator, which is exact for the
    piecewise-constant controls a waveform generator emits.  An adaptive
    Runge-Kutta stepper must NOT be used here without bounding its step:
    it selects step sizes from local error estimates on a smooth region
    and will jump over a 160 ns pi pulse inside a 10 us window, silently
    returning the identity.  Verification test V2 exists to catch this.
    """
    t_eval = config.output_times(float(t[-1])) if t_eval is None else t_eval
    dt = float(t[1] - t[0])
    max_dt = config.MAX_DT_FACTOR * dt if max_dt is None else max_dt
    y0 = DensityMatrix(RHO_PLUS) if dissipative else Statevector(PLUS)
    res = _solver(dissipative).solve(
        t_span=[float(t[0]), float(t[-1])], y0=y0,
        signals=_signals(dt, wx, wy, dz), t_eval=t_eval,
        method=config.SOLVER_METHOD, max_dt=max_dt)
    return np.array([np.asarray(s.data) for s in res.y])


def ideal_states(t, wx, wy, dz, t_eval=None):
    """Noiseless, dissipation-free trajectory: the state the pulse is
    trying to produce.  Needed because a DD sequence deliberately
    inverts the qubit, so <sigma_x> alone cannot separate an intended
    rotation from noise-induced error."""
    psi = evolve(t, wx, wy, dz, t_eval=t_eval, dissipative=False)
    return psi


def as_density(arr):
    """Accept either a stack of state vectors, shape (n, 2), or a stack of
    density matrices, shape (n, 2, 2), and return density matrices."""
    arr = np.asarray(arr)
    if arr.ndim == 2:
        return np.einsum("ki,kj->kij", arr, arr.conj())
    return arr


def expectations(rhos):
    """<sigma_x>, <sigma_y>, <sigma_z> for a stack of density matrices."""
    rhos = as_density(rhos)
    return (np.real(np.einsum("ij,kji->k", SX, rhos)),
            np.real(np.einsum("ij,kji->k", SY, rhos)),
            np.real(np.einsum("ij,kji->k", SZ, rhos)))


def fidelity_to(psi_ideal, rhos):
    """F(t) = <psi_ideal(t)| rho(t) |psi_ideal(t)>."""
    rhos = as_density(rhos)
    return np.real(np.einsum("ki,kij,kj->k",
                             psi_ideal.conj(), rhos, psi_ideal))



# Independent QuTiP implementation, used only for cross-validation

def evolve_qutip(t, wx, wy, dz, t_eval=None):
    """Same problem, solved with QuTiP's mesolve.  Import is local so
    that QuTiP is an optional dependency of the project."""
    import qutip as qt
    t_eval = config.output_times(float(t[-1])) if t_eval is None else t_eval
    H = [[0.5 * qt.sigmax(), np.asarray(wx, float)],
         [0.5 * qt.sigmay(), np.asarray(wy, float)],
         [0.5 * qt.sigmaz(), np.asarray(dz, float)]]
    c_ops = [qt.Qobj(op) for op in collapse_operators()]
    res = qt.mesolve(H, qt.Qobj(PLUS.reshape(2, 1)), t, c_ops=c_ops,
                     e_ops=[qt.sigmax(), qt.sigmay(), qt.sigmaz()],
                     options={"atol": 1e-8, "rtol": 1e-6, "nsteps": 50000})
    out = np.array([np.real(e) for e in res.expect])
    return np.array([np.interp(t_eval, t, row) for row in out])
