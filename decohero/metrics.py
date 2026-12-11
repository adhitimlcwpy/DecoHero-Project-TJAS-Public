"""
Monte-Carlo evaluation of a control sequence, with uncertainties.

Two design rules -->

1. Common random numbers.Realization i uses seed SEED_BASE + i for
   EVERY pulse, so two sequences are always compared on identical noise
   trajectories.The per-realization differences are then paired, and a
   small mean difference can be tested properly instead of being buried
   under between-sample variance.

2. Fidelity to the intended trajectory is the figure of merit. A DD
   sequence inverts the qubit on purpose, so the area under <sigma_x>
   penalises it for working as designed; F(t) is defined identically for
   refocusing sequences and for envelope pulses.
   
"""

import numpy as np
from scipy.integrate import simpson
from scipy.optimize import curve_fit

from . import config, noise, simulator


def run_mc(t, wx, wy, dz, n_realizations=128, noise_type="quasistatic",
           sigma=None, seed_base=None, t_eval=None, dissipative=True):
    sigma = config.NOISE_SIGMA if sigma is None else sigma
    seed_base = config.SEED_BASE if seed_base is None else seed_base
    t_eval = config.output_times(float(t[-1])) if t_eval is None else t_eval

    psi_ideal = simulator.ideal_states(t, wx, wy, dz, t_eval=t_eval)
    xs, ys, zs, fs = [], [], [], []
    for i in range(n_realizations):
        rng = np.random.default_rng(seed_base + i)
        dn = noise.sample(t, noise_type, sigma, rng)
        rhos = simulator.evolve(t, wx, wy, dz + dn, t_eval=t_eval,
                                dissipative=dissipative)
        x, y, z = simulator.expectations(rhos)
        xs.append(x); ys.append(y); zs.append(z)
        fs.append(simulator.fidelity_to(psi_ideal, rhos))

    xs, ys, zs, fs = map(np.array, (xs, ys, zs, fs))
    x, y, z = xs.mean(0), ys.mean(0), zs.mean(0)
    return {"t": t_eval, "x": x, "y": y, "z": z,
            "r": np.sqrt(x ** 2 + y ** 2 + z ** 2),
            "F": fs.mean(0), "F_all": fs, "x_all": xs,
            "n": n_realizations}


def fit_decay(t, curve, form="gaussian"):
    #form='gaussian'    -> A exp(-(t/T)^2) + C, quasistatic dephasing
    #form='exponential' -> A exp(-t/T) + C, Markovian dephasing
    if form == "gaussian":
        model = lambda tt, A, T, C: A * np.exp(-(tt / T) ** 2) + C
    else:
        model = lambda tt, A, T, C: A * np.exp(-tt / T) + C
    p0 = [curve[0] - curve[-1], max((t[-1] - t[0]) / 3.0, 1e-6), curve[-1]]
    try:
        popt, pcov = curve_fit(model, t, curve, p0=p0, maxfev=20000)
        err = float(np.sqrt(np.diag(pcov))[1])
        return {"A": float(popt[0]), "T2_star": float(abs(popt[1])),
                "T2_star_err": err, "C": float(popt[2]), "form": form}
    except Exception:
        return {"A": np.nan, "T2_star": np.nan, "T2_star_err": np.nan,
                "C": np.nan, "form": form}


def evaluate(t, wx, wy, dz, **kw):
    #Full metric set for one control sequence, with uncertainties.
    out = run_mc(t, wx, wy, dz, **kw)
    te = out["t"]
    per_real = np.array([simpson(f, x=te) for f in out["F_all"]])
    n = out["n"]
    sem = float(per_real.std(ddof=1) / np.sqrt(n)) if n > 1 else np.nan
    fit = fit_decay(te, out["F"])
    return {"auc_F": float(per_real.mean()), "auc_F_sem": sem,
            "final_F": float(out["F"][-1]),
            "final_x": float(out["x"][-1]),
            "final_r": float(out["r"][-1]),
            "T2_star": fit["T2_star"], "T2_star_err": fit["T2_star_err"],
            "fit": fit, "curves": out}


def paired_difference(res_a, res_b):
    # Paired difference in fidelity AUC, A - B, with standard error and
    # a paired t statistic.  Valid because both used the same seeds.
    te = res_a["curves"]["t"]
    a = np.array([simpson(f, x=te) for f in res_a["curves"]["F_all"]])
    b = np.array([simpson(f, x=te) for f in res_b["curves"]["F_all"]])
    d = a - b
    n = len(d)
    sem = float(d.std(ddof=1) / np.sqrt(n))
    return {"mean_diff": float(d.mean()), "sem": sem,
            "t_stat": float(d.mean() / sem) if sem > 0 else float("inf"),
            "n": n,
            "ci95": [float(d.mean() - 1.96 * sem),
                     float(d.mean() + 1.96 * sem)]}
