# DecoHero

Generating noise-adaptive control pulses to extend coherence in
simulated superconducting qubits.

Adhiti Murthy, Plano West Senior High School

---

## What this does

Simulates a single superconducting qubit as a driven, dephasing
two-level system, evaluates standard control sequences against
stochastic noise with a prescribed power spectral density, then builds
and optimises a new sequence from whichever ones perform best in the
noise environment actually present.

Three stages:

1. **Rank** every sequence in the library by the area under its
   fidelity curve, under the measured noise.
2. **Synthesise** a new sequence from the median features of the
   top-k, with analytically calibrated pi pulses.
3. **Refine** it by gradient ascent over pulse amplitudes and timings
   (GRAPE).

The physics engine is Qiskit Dynamics (IBM). Device parameters come
from a real IBM calibration snapshot rather than invented values.

---

## Install

Requires Python 3.10 or newer.

```bash
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

**The pinned versions matter.** `qiskit-dynamics` 0.6.0 requires
`qiskit<=1.3`, while current `qiskit-ibm-runtime` requires
`qiskit>=2`. Installing without the pins will upgrade Qiskit and break
Dynamics with an `ImportError` about `BackendConfigurationError`. If
that happens:

```bash
pip install "qiskit==1.3.0" "qiskit-dynamics==0.6.0" "qiskit-ibm-runtime==0.34.0"
```

Check it worked:

```bash
python -c "import qiskit, qiskit_dynamics; print(qiskit.__version__, qiskit_dynamics.__version__)"
# expected: 1.3.0 0.6.0
```

---

## Run

### 1. Verify the model (about 8 minutes)

```bash
python validate.py
```

Seven checks, each with an independently known answer. **Do this
first and read the output.** If any check fails, the study results
are not trustworthy. Expected results:

| Test | Checks | Expected |
|------|--------|----------|
| V1 | pi-pulse area calibration | 3.141593 rad, 0.0000% error |
| V2 | solver resolves the pulse | noiseless pi pulse gives exactly -1 |
| V3 | free decay vs `exp(-sigma^2 t^2/2)` | fitted T2* about 5.3 us vs 5.0 predicted |
| V4 | Hahn echo refocusing | echo about 0.9996 vs free evolution about 0.002 |
| V5 | Qiskit Dynamics vs QuTiP | endpoint agreement about 1e-4 |
| V6 | Monte-Carlo convergence | standard error halves per 4x realizations |
| V7 | DD advantage vs noise spectrum | large for quasistatic, near zero for white |

V5 needs QuTiP (`pip install qutip`). It is optional; the test skips
itself if QuTiP is missing, but the cross-solver agreement is a strong
verification result worth having in the paper.

### 2. Run the study (about 25 to 45 minutes)

```bash
python run_study.py            # full run
python run_study.py --quick    # 6-minute smoke test, NOT for the paper
```

Writes to `results/`:

- `summary.json` — every number, machine readable
- `table_<noise>.csv` — ranking per noise type
- `table_comparisons.csv` — paired differences with t statistics
- `fig_*.png` — all figures

### 3. Re-run the optimiser stage only (about 30 minutes)

```bash
python retune.py
```

Runs stage 3 with the amplitude-and-position parametrisation, which
keeps the synthesised timing inside the search space. Writes
`results/retune.json`.

---

## Package layout

```
decohero/
  config.py      physical constants and device parameters, with provenance
  noise.py       PSD-based stochastic detuning generators
  pulses.py      pulse library, pi-calibrated
  simulator.py   Qiskit Dynamics engine; QuTiP cross-check
  metrics.py     Monte Carlo, fidelity, paired statistics
  pipeline.py    ranking, synthesis, GRAPE
validate.py      verification suite
run_study.py     full study driver
retune.py        stage-3-only re-run
```

---

## Design notes worth knowing before you defend this

**Why fidelity and not <sigma_x>.** A decoupling sequence inverts the
qubit on purpose, so the area under <sigma_x> penalises it for working
as designed. `F(t) = <psi_ideal(t)| rho(t) |psi_ideal(t)>` measures
the deviation from what the pulse *intends*, and is defined
identically for refocusing sequences and envelope pulses.

**Why common random numbers.** Realization *i* uses seed
`SEED_BASE + i` for every sequence, so two sequences always see
identical noise. Differences are then paired and a small gap can be
tested properly. Comparing independent samples cannot settle
differences this size.

**Why a matrix-exponential propagator.** The controls are piecewise
constant, so the exponential propagator is exact for them. It is also
safer than an adaptive Runge-Kutta stepper, which selects step sizes
from local error estimates on smooth regions and will step straight
over a 160 ns pi pulse inside a 10 us window, silently returning the
identity. Test V2 exists to catch exactly that.

**Why the noise is normalised across an ensemble.** Standardising each
realization individually subtracts its own mean. For 1/f noise that
mean is the dominant low-frequency component, which is precisely what
decoupling refocuses. Removing it makes every sequence look equally
good.

**Why the identity penalty in GRAPE.** Because the reference
trajectory is the pulse's own noiseless evolution, an unconstrained
optimiser can raise F by driving the state toward a Bloch pole, where
sigma_z noise cannot dephase it. That is real physics, but it abandons
the stored superposition instead of protecting it. Set
`identity_penalty=0` to study the unconstrained case deliberately.

**What DRAG can and cannot show here.** DRAG suppresses leakage into
the |2> state. A strict two-level model has no |2>, so DRAG cannot
demonstrate its intended advantage. Its null result is a property of
the model, not of the technique.

---

## Device parameters

Read at import from `qiskit-ibm-runtime`'s `FakeManilaV2`, a
calibration snapshot of the retired `ibmq_manila` processor:

| Parameter | Value |
|-----------|-------|
| T1 | 131.5 us |
| T2 | 102.2 us |
| qubit frequency | 4.9624 GHz |
| device dt | 0.2222 ns |

If `qiskit-ibm-runtime` is unavailable the same values are used as
literals and a warning is printed, so results reproduce either way.

Simulation window is 10 us with a detuning-noise amplitude of
0.2828 rad/us, giving a quasistatic T2* of 5 us — short compared with
the intrinsic T2, which is what makes the non-Markovian component the
thing worth refocusing.
