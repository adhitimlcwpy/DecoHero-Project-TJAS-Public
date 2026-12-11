"""
Outputs -->
results/summary.json              every number, machine readable
results/table_<noise>.csv         library ranking per noise type
results/table_comparisons.csv     paired differences with t statistics
results/fig_psd.png               noise power spectral densities
results/fig_fidelity_<noise>.png  F(t) for every sequence
results/fig_waveform_<noise>.png  the generated pulse
results/fig_grape_<noise>.png     optimiser convergence
results/fig_bloch_<label>.png     ensemble Bloch trajectories
"""

import argparse, csv, json, os, time
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from decohero import config, metrics, noise, pipeline, pulses, simulator

ap = argparse.ArgumentParser()
ap.add_argument("--quick", action="store_true")
args = ap.parse_args()

OUT = "results"
os.makedirs(OUT, exist_ok=True)

N_RANK = 16 if args.quick else 64
N_VAL = 32 if args.quick else 256
N_OPT = 4 if args.quick else 8
ITERS = 3 if args.quick else 12
SEGMENTS = 6 if args.quick else 10
# GRAPE an costly step; run it where refocusing is physically
# possible. White noise is included in the ranking study but not
# optimised, because no control sequence here can refocus it.
GRAPE_ON = ["quasistatic"] if args.quick else ["quasistatic", "1/f"]


def slug(s):
    return s.replace("/", "").replace(" ", "_")


def save_psd():
    t = config.time_grid()
    plt.figure(figsize=(6.5, 4))
    for nt in ["white", "1/f", "1/f2", "lorentzian"]:
        f, p = noise.measured_psd(t, nt, config.NOISE_SIGMA,
                                  n_realizations=64)
        plt.loglog(f[1:], p[1:], lw=1.2, label=nt)
    plt.xlabel("Frequency (cycles/$\\mu$s)")
    plt.ylabel("$S_\\delta(f)$ (arb. units)")
    plt.title("Detuning-noise power spectral densities")
    plt.legend(); plt.grid(True, which="both", alpha=0.3)
    plt.tight_layout(); plt.savefig(f"{OUT}/fig_psd.png", dpi=200); plt.close()


def save_bloch(noise_type="quasistatic", n=None):
    n = N_RANK if n is None else n
    for label, gen in [("free_evolution", pulses.free_evolution),
                       ("udd8", lambda T, sr: pulses.udd(T, sr, n=8))]:
        t, wx, wy, dz = gen(config.TOTAL_US, config.SAMPLE_RATE)
        out = metrics.run_mc(t, wx, wy, dz, n_realizations=n,
                             noise_type=noise_type)
        fig = plt.figure(figsize=(4.6, 4.6))
        ax = fig.add_subplot(111, projection="3d")
        u, v = np.mgrid[0:2 * np.pi:40j, 0:np.pi:20j]
        ax.plot_wireframe(np.cos(u) * np.sin(v), np.sin(u) * np.sin(v),
                          np.cos(v), color="gray", alpha=0.15, lw=0.4)
        ax.plot(out["x"], out["y"], out["z"], "r", lw=1.5)
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
        ax.set_xlabel("X"); ax.set_ylabel("Y"); ax.set_zlabel("Z")
        ax.set_title(f"Ensemble-averaged Bloch path\n{label}, {noise_type}")
        plt.tight_layout()
        plt.savefig(f"{OUT}/fig_bloch_{label}.png", dpi=200); plt.close()


def figures_for(nt, out):
    t_out = out["heuristic"]["curves"]["t"]
    plt.figure(figsize=(7.2, 4.2))
    for name, m in out["ranking"]:
        style = "k-" if name == "Free evolution" else "-"
        plt.plot(t_out, m["curves"]["F"], style, lw=1.1, label=name)
    plt.plot(t_out, out["grape"]["curves"]["F"], "r--", lw=2.2,
             label="Generated (GRAPE)")
    plt.xlabel("Time ($\\mu$s)")
    plt.ylabel("Fidelity to intended state $F(t)$")
    plt.title(f"{nt} noise, $\\sigma$ = {config.NOISE_SIGMA:.3f} rad/$\\mu$s")
    plt.legend(fontsize=7, ncol=2); plt.grid(alpha=0.3); plt.tight_layout()
    plt.savefig(f"{OUT}/fig_fidelity_{slug(nt)}.png", dpi=200); plt.close()

    g = out["grape_raw"]; t = out["t"]
    fig, ax = plt.subplots(2, 1, figsize=(7.2, 4.4), sharex=True)
    ax[0].plot(t, g["wx"], lw=1.0, label="$\\Omega_x(t)$")
    ax[0].plot(t, g["wy"], lw=1.0, label="$\\Omega_y(t)$")
    ax[0].axhline(config.MAX_RABI, color="k", ls=":", lw=0.8,
                  label="hardware limit")
    ax[0].axhline(-config.MAX_RABI, color="k", ls=":", lw=0.8)
    ax[0].set_ylabel("rad/$\\mu$s"); ax[0].legend(fontsize=7)
    ax[0].set_title(f"Generated pulse after GRAPE ({nt})")
    hb = out["ranking"][0][1]["waveform"]
    ax[1].plot(t, np.sqrt(hb[1] ** 2 + hb[2] ** 2), lw=1.0,
               label=f"best library: {out['ranking'][0][0]}")
    ax[1].set_xlabel("Time ($\\mu$s)"); ax[1].set_ylabel("|$\\Omega$| rad/$\\mu$s")
    ax[1].legend(fontsize=7)
    for a in ax:
        a.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig_waveform_{slug(nt)}.png", dpi=200); plt.close()

    plt.figure(figsize=(5, 3.2))
    plt.plot(range(len(g["history"])), g["history"], "o-")
    plt.xlabel("GRAPE iteration"); plt.ylabel("Objective $J$")
    plt.title(f"Convergence ({nt})"); plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(f"{OUT}/fig_grape_{slug(nt)}.png", dpi=200); plt.close()


def main():
    t_start = time.time()
    summary = {"config": config.summary(),
               "settings": {"n_rank": N_RANK, "n_val": N_VAL, "n_opt": N_OPT,
                            "grape_iterations": ITERS, "segments": SEGMENTS,
                            "grape_on": GRAPE_ON, "quick": args.quick},
               "studies": {}}
    print(f"DecoHero study | device {config.DEVICE_NAME}")
    print(f"window {config.TOTAL_US} us, sigma {config.NOISE_SIGMA:.4f} rad/us")
    save_psd()
    comp_rows = []

    for nt in config.NOISE_TYPES:
        print(f"\n{'='*66}\nNOISE: {nt}\n{'='*66}")
        if nt in GRAPE_ON:
            out = pipeline.run_full_pipeline(
                nt, n_rank=N_RANK, n_val=N_VAL, n_opt=N_OPT,
                iterations=ITERS, segments=SEGMENTS, verbose=True)
        else:
            results, ranking = pipeline.rank_library(nt,
                                                     n_realizations=N_RANK)
            best = next(n for n, _ in ranking if n != "Free evolution")
            out = {"results": results, "ranking": ranking,
                   "best_library": best, "t": results[best]["waveform"][0],
                   "comparisons": {"best_library_vs_free":
                                   metrics.paired_difference(
                                       results[best],
                                       results["Free evolution"])}}

        print(f"\n  {'sequence':<20}{'AUC(F)':>10}{'SEM':>9}"
              f"{'final F':>10}{'T2* us':>9}")
        rows = []
        for name, m in out["ranking"]:
            print(f"  {name:<20}{m['auc_F']:>10.4f}{m['auc_F_sem']:>9.4f}"
                  f"{m['final_F']:>10.4f}{m['T2_star']:>9.3f}")
            rows.append({"sequence": name, "auc_F": m["auc_F"],
                         "auc_F_sem": m["auc_F_sem"],
                         "final_F": m["final_F"], "final_x": m["final_x"],
                         "T2_star_us": m["T2_star"],
                         "T2_star_err_us": m["T2_star_err"]})
        if "grape" in out:
            for lbl, m in [("Synthesised (heuristic)", out["heuristic"]),
                           ("Generated (GRAPE)", out["grape"])]:
                print(f"  {lbl:<20}{m['auc_F']:>10.4f}{m['auc_F_sem']:>9.4f}"
                      f"{m['final_F']:>10.4f}{m['T2_star']:>9.3f}")
                rows.append({"sequence": lbl, "auc_F": m["auc_F"],
                             "auc_F_sem": m["auc_F_sem"],
                             "final_F": m["final_F"], "final_x": m["final_x"],
                             "T2_star_us": m["T2_star"],
                             "T2_star_err_us": m["T2_star_err"]})
            figures_for(nt, out)

        with open(f"{OUT}/table_{slug(nt)}.csv", "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(rows)

        print("\n  paired comparisons:")
        for k, v in out["comparisons"].items():
            print(f"    {k:<26} dAUC = {v['mean_diff']:+.5f} "
                  f"+/- {v['sem']:.5f}   t = {v['t_stat']:+8.1f}")
            comp_rows.append({"noise": nt, "comparison": k,
                              "mean_diff": v["mean_diff"], "sem": v["sem"],
                              "t_stat": v["t_stat"], "n": v["n"],
                              "ci95_low": v["ci95"][0],
                              "ci95_high": v["ci95"][1]})

        rec = {"table": rows, "comparisons": out["comparisons"],
               "best_library": out["best_library"]}
        if "grape" in out:
            rec["synthesis_info"] = {
                k: out["synthesis_info"][k]
                for k in ("source", "n_bangs", "axis")}
            rec["grape_history"] = out["grape_raw"]["history"]
            rec["grape_peak_rabi"] = out["grape_raw"]["peak_rabi"]
            rec["grape_within_hardware_limit"] = \
                out["grape_raw"]["within_hardware_limit"]
        summary["studies"][nt] = rec

    with open(f"{OUT}/table_comparisons.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(comp_rows[0].keys()))
        w.writeheader(); w.writerows(comp_rows)

    print("\nBloch trajectories...")
    save_bloch()
    summary["runtime_s"] = time.time() - t_start
    with open(f"{OUT}/summary.json", "w") as fh:
        json.dump(summary, fh, indent=2, default=float)
    print(f"\nDone in {summary['runtime_s']/60:.1f} min. "
          f"Everything is in ./{OUT}/")


if __name__ == "__main__":
    main()
