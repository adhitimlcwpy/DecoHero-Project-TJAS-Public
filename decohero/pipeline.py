"""
The three-stage pulse-generation pipeline.

  Stage 1  rank every library sequence by fidelity AUC under the noise
           actually present
  Stage 2  synthesise a new sequence from the median features of the
           top-k, with pi-calibrated bangs
  Stage 3  refine it by gradient ascent (GRAPE)

Stage 3 computes dJ/du by central differences on a fixed set of noise
realizations.  Holding the seeds fixed makes J a deterministic function
of the controls, which is what makes a finite difference a gradient
estimate rather than a difference of two noisy samples.

"""

import numpy as np
from scipy.integrate import simpson

from . import config, metrics, pulses, simulator


# Stage 1
def rank_library(noise_type, n_realizations=128, total_us=None,
                 sample_rate=None, sigma=None, seed_base=None, library=None):
    total_us = config.TOTAL_US if total_us is None else total_us
    sample_rate = config.SAMPLE_RATE if sample_rate is None else sample_rate
    library = pulses.LIBRARY if library is None else library
    results = {}
    for name, gen in library.items():
        t, wx, wy, dz = gen(total_us, sample_rate)
        m = metrics.evaluate(t, wx, wy, dz, n_realizations=n_realizations,
                             noise_type=noise_type, sigma=sigma,
                             seed_base=seed_base)
        m["waveform"] = (t, wx, wy, dz)
        m["features"] = pulses.features(t, wx, wy, dz)
        results[name] = m
    ranking = sorted(results.items(), key=lambda kv: kv[1]["auc_F"],
                     reverse=True)
    return results, ranking


# Stage 2
def synthesise(results, ranking, topk=3, total_us=None, sample_rate=None):
    """Median-feature synthesis from the top-k sequences."""
    total_us = config.TOTAL_US if total_us is None else total_us
    sample_rate = config.SAMPLE_RATE if sample_rate is None else sample_rate
    top = [n for n, _ in ranking[:topk]]
    feats = [results[n]["features"] for n in top]
    med = {k: float(np.median([f[k] for f in feats])) for k in feats[0]}

    n_bangs = max(1, int(round(med["num_bangs"])))
    t = config.time_grid(total_us, sample_rate)
    centres = [total_us * np.sin(np.pi * j / (2 * n_bangs + 2)) ** 2
               for j in range(1, n_bangs + 1)]
    axis = "y" if med["y_fraction"] < 0.5 else "x"
    wx, wy = pulses._bang_train(t, centres, [axis] * n_bangs)
    info = {"source": top, "median_features": med, "n_bangs": n_bangs,
            "axis": axis, "centres": centres}
    return t, wx, wy, np.zeros_like(t), info


# Stage 3
def to_segments(t, wx, wy, m=12):
    edges = np.linspace(t[0], t[-1], m + 1)
    sx, sy = [], []
    for k in range(m):
        sel = (t >= edges[k]) & (t <= edges[k + 1])
        if sel.any():
            sx.append(float(wx[sel][np.argmax(np.abs(wx[sel]))]))
            sy.append(float(wy[sel][np.argmax(np.abs(wy[sel]))]))
        else:
            sx.append(0.0); sy.append(0.0)
    return np.array(sx), np.array(sy)


def from_segments(t, seg_x, seg_y, width=None):
    """Expand segment amplitudes onto the fine grid as a sum of Gaussian
    kernels, keeping the waveform band-limited and hardware-plausible."""
    width = config.PI_WIDTH_US if width is None else width
    m = len(seg_x)
    edges = np.linspace(t[0], t[-1], m + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    wx = np.zeros_like(t); wy = np.zeros_like(t)
    for k in range(m):
        shape = np.exp(-0.5 * ((t - centres[k]) / width) ** 2)
        wx += seg_x[k] * shape
        wy += seg_y[k] * shape
    return wx, wy


def objective(t, seg_x, seg_y, n_opt, noise_type, sigma, seed_base,
              identity_penalty=5.0):
    """
    J = AUC of F(t), minus a penalty for failing to return the qubit
    to |+>.

    The penalty matters,because the reference trajectory is the
    pulse's own noiseless evolution, an unconstrained optimiser can
    raise F simply by driving the state toward a Bloch pole, where
    sigma_z noise cannot dephase it. So it abandons the stored superposition rather than protecting it.
    so set identity_penalty=0 to study that unconstrained case deliberately.
    
    """
    wx, wy = from_segments(t, seg_x, seg_y)
    dz = np.zeros_like(t)
    out = metrics.run_mc(t, wx, wy, dz, n_realizations=n_opt,
                         noise_type=noise_type, sigma=sigma,
                         seed_base=seed_base)
    J = float(simpson(out["F"], x=out["t"]))
    if identity_penalty:
        psi = simulator.ideal_states(t, wx, wy, dz,
                                     t_eval=np.array([t[0], t[-1]]))[-1]
        overlap = float(abs(np.vdot(simulator.PLUS, psi)) ** 2)
        J -= identity_penalty * (1.0 - overlap)
    return J


def grape(t, seg_x0, seg_y0, noise_type, n_opt=16, sigma=None,
          seed_base=None, iterations=15, step0=0.3, fd_eps=0.05,
          max_amp=None, identity_penalty=5.0, verbose=True):
    """Numerical gradient ascent with a backtracking line search."""
    sigma = config.NOISE_SIGMA if sigma is None else sigma
    seed_base = config.SEED_BASE if seed_base is None else seed_base
    max_amp = config.MAX_RABI if max_amp is None else max_amp

    seg_x = np.array(seg_x0, float)
    seg_y = np.array(seg_y0, float)
    args = (n_opt, noise_type, sigma, seed_base, identity_penalty)
    J = objective(t, seg_x, seg_y, *args)
    history = [J]
    scale = max(float(np.abs(np.concatenate([seg_x, seg_y])).max()), 1e-9)

    for it in range(iterations):
        h = fd_eps * scale
        gx = np.zeros_like(seg_x); gy = np.zeros_like(seg_y)
        for k in range(len(seg_x)):
            up = seg_x.copy(); dn = seg_x.copy()
            up[k] += h; dn[k] -= h
            gx[k] = (objective(t, up, seg_y, *args)
                     - objective(t, dn, seg_y, *args)) / (2 * h)
        for k in range(len(seg_y)):
            up = seg_y.copy(); dn = seg_y.copy()
            up[k] += h; dn[k] -= h
            gy[k] = (objective(t, seg_x, up, *args)
                     - objective(t, seg_x, dn, *args)) / (2 * h)

        gnorm = float(np.sqrt((gx ** 2).sum() + (gy ** 2).sum()))
        if gnorm < 1e-12:
            break
        step = step0 * scale / gnorm
        improved = False
        for _ in range(6):
            cx = np.clip(seg_x + step * gx, -max_amp, max_amp)
            cy = np.clip(seg_y + step * gy, -max_amp, max_amp)
            Jc = objective(t, cx, cy, *args)
            if Jc > J:
                seg_x, seg_y, J = cx, cy, Jc
                improved = True
                break
            step *= 0.5
        history.append(J)
        if verbose:
            print(f"    iter {it+1:2d}:  J = {J:.6f}   |grad| = {gnorm:.3e}")
        if not improved:
            if verbose:
                print("    line search failed; converged")
            break

    wx, wy = from_segments(t, seg_x, seg_y)
    peak = float(np.max(np.sqrt(wx ** 2 + wy ** 2)))
    return {"wx": wx, "wy": wy, "seg_x": seg_x, "seg_y": seg_y, "J": J,
            "history": history, "peak_rabi": peak,
            "within_hardware_limit": bool(peak <= config.MAX_RABI)}


def run_full_pipeline(noise_type, n_rank=128, n_val=256, n_opt=16,
                      iterations=15, segments=12, topk=3, verbose=True):
    """Stages 1 to 3, plus validation of every claim at n_val."""
    if verbose:
        print(f"  stage 1: ranking library under {noise_type} noise")
    results, ranking = rank_library(noise_type, n_realizations=n_rank)

    if verbose:
        print(f"  stage 2: synthesising from top-{topk}")
    t, hx, hy, hz, info = synthesise(results, ranking, topk=topk)
    m_heur = metrics.evaluate(t, hx, hy, hz, n_realizations=n_val,
                              noise_type=noise_type)

    if verbose:
        print("  stage 3: gradient ascent")
    sx, sy = to_segments(t, hx, hy, m=segments)
    g = grape(t, sx, sy, noise_type, n_opt=n_opt, iterations=iterations,
              verbose=verbose)
    m_grape = metrics.evaluate(t, g["wx"], g["wy"], np.zeros_like(t),
                               n_realizations=n_val, noise_type=noise_type)

    best_lib = next(n for n, _ in ranking if n != "Free evolution")
    m_best = metrics.evaluate(*results[best_lib]["waveform"],
                              n_realizations=n_val, noise_type=noise_type)
    m_free = metrics.evaluate(*results["Free evolution"]["waveform"],
                              n_realizations=n_val, noise_type=noise_type)

    comparisons = {
        "grape_vs_best_library": metrics.paired_difference(m_grape, m_best),
        "grape_vs_heuristic": metrics.paired_difference(m_grape, m_heur),
        "grape_vs_free": metrics.paired_difference(m_grape, m_free),
        "best_library_vs_free": metrics.paired_difference(m_best, m_free),
        "heuristic_vs_free": metrics.paired_difference(m_heur, m_free),
    }
    return {"results": results, "ranking": ranking, "synthesis_info": info,
            "heuristic": m_heur, "grape": m_grape, "grape_raw": g,
            "best_library": best_lib, "m_best": m_best, "m_free": m_free,
            "comparisons": comparisons, "t": t}


# Stage 3
def bangs_to_params(centres, amps):
    """Parameter vector [amplitudes..., positions...]."""
    return np.concatenate([np.asarray(amps, float), np.asarray(centres, float)])


def params_to_waveform(t, params, axis="y", width=None):
    width = config.PI_WIDTH_US if width is None else width
    m = len(params) // 2
    amps, cents = params[:m], params[m:]
    wx = np.zeros_like(t); wy = np.zeros_like(t)
    for a, c in zip(amps, cents):
        b = a * np.exp(-0.5 * ((t - c) / width) ** 2)
        if axis == "x":
            wx += b
        else:
            wy += b
    return wx, wy


def objective_bangs(t, params, axis, n_opt, noise_type, sigma, seed_base,
                    identity_penalty=5.0):
    wx, wy = params_to_waveform(t, params, axis)
    dz = np.zeros_like(t)
    out = metrics.run_mc(t, wx, wy, dz, n_realizations=n_opt,
                         noise_type=noise_type, sigma=sigma,
                         seed_base=seed_base)
    J = float(simpson(out["F"], x=out["t"]))
    if identity_penalty:
        psi = simulator.ideal_states(t, wx, wy, dz,
                                     t_eval=np.array([t[0], t[-1]]))[-1]
        J -= identity_penalty * (1.0 - float(abs(np.vdot(simulator.PLUS, psi)) ** 2))
    return J


def grape_bangs(t, centres, axis, noise_type, n_opt=8, sigma=None,
                seed_base=None, iterations=15, identity_penalty=5.0,
                amp_step=0.02, pos_step=0.02, verbose=True):
    """
    Gradient ascent over pi-pulse AMPLITUDES and POSITIONS.

    This parametrisation keeps the timing produced by the synthesis
    stage inside the search space.  The previous equal-segment
    parametrisation discarded it, so the optimiser was structurally
    unable to represent let alone trying to improve on a Uhrig-timed
    sequence. Amplitudes and positions are stepped with separately
    scaled gradients because they carry different units.
    
    """
    sigma = config.NOISE_SIGMA if sigma is None else sigma
    seed_base = config.SEED_BASE if seed_base is None else seed_base
    T = float(t[-1])
    m = len(centres)
    amps = np.full(m, pulses.pi_amplitude())
    p = bangs_to_params(centres, amps)
    args = (axis, n_opt, noise_type, sigma, seed_base, identity_penalty)
    J = objective_bangs(t, p, *args)
    history = [J]
    amp_scale = float(pulses.pi_amplitude())

    for it in range(iterations):
        grad = np.zeros_like(p)
        for k in range(len(p)):
            h = 0.02 * amp_scale if k < m else 0.02 * T
            up = p.copy(); dn = p.copy()
            up[k] += h; dn[k] -= h
            grad[k] = (objective_bangs(t, up, *args)
                       - objective_bangs(t, dn, *args)) / (2 * h)
        ga, gp = grad[:m], grad[m:]
        na = np.linalg.norm(ga) + 1e-15
        ng = np.linalg.norm(gp) + 1e-15
        improved = False
        sa, sp = amp_step * amp_scale / na, pos_step * T / ng
        for _ in range(10):                       # backtracking
            cand = p.copy()
            cand[:m] = np.clip(p[:m] + sa * ga, 0.0, config.MAX_RABI)
            cand[m:] = np.clip(p[m:] + sp * gp, 0.05 * T, 0.95 * T)
            Jc = objective_bangs(t, cand, *args)
            if Jc > J:
                p, J = cand, Jc
                improved = True
                break
            sa *= 0.5; sp *= 0.5
        history.append(J)
        if verbose:
            print(f"    iter {it+1:2d}:  J = {J:.6f}  "
                  f"|g_amp| = {na:.2e}  |g_pos| = {ng:.2e}")
        if not improved:
            if verbose:
                print("    converged (line search exhausted)")
            break

    wx, wy = params_to_waveform(t, p, axis)
    peak = float(np.max(np.sqrt(wx ** 2 + wy ** 2)))
    return {"wx": wx, "wy": wy, "params": p, "amps": p[:m],
            "centres": p[m:], "J": J, "history": history,
            "peak_rabi": peak,
            "within_hardware_limit": bool(peak <= config.MAX_RABI)}
