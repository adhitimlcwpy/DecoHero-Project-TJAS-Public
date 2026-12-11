"""Re-run stage 3 only, with the corrected bang parametrisation."""
import json, numpy as np
from decohero import config, metrics, pipeline, pulses

N_RANK, N_VAL, N_OPT, ITERS = 64, 256, 8, 15
out = {}
for nt in ["quasistatic", "1/f"]:
    print(f"\n===== {nt} =====", flush=True)
    results, ranking = pipeline.rank_library(nt, n_realizations=N_RANK)
    t, hx, hy, hz, info = pipeline.synthesise(results, ranking, topk=3)
    print(f"  synthesised {info['n_bangs']} bangs from {info['source']}", flush=True)
    m_heur = metrics.evaluate(t, hx, hy, hz, n_realizations=N_VAL, noise_type=nt)
    g = pipeline.grape_bangs(t, info["centres"], info["axis"], nt,
                             n_opt=N_OPT, iterations=ITERS, verbose=True)
    m_g = metrics.evaluate(t, g["wx"], g["wy"], np.zeros_like(t),
                           n_realizations=N_VAL, noise_type=nt)
    best = next(n for n, _ in ranking if n != "Free evolution")
    m_b = metrics.evaluate(*results[best]["waveform"], n_realizations=N_VAL, noise_type=nt)
    m_f = metrics.evaluate(*results["Free evolution"]["waveform"],
                           n_realizations=N_VAL, noise_type=nt)
    comps = {"grape_vs_best_library": metrics.paired_difference(m_g, m_b),
             "grape_vs_heuristic": metrics.paired_difference(m_g, m_heur),
             "grape_vs_free": metrics.paired_difference(m_g, m_f),
             "best_library_vs_free": metrics.paired_difference(m_b, m_f)}
    print(f"  best library = {best}", flush=True)
    print(f"  heuristic AUC = {m_heur['auc_F']:.4f}  GRAPE AUC = {m_g['auc_F']:.4f}"
          f"  {best} AUC = {m_b['auc_F']:.4f}", flush=True)
    for k, v in comps.items():
        print(f"    {k:<24} {v['mean_diff']:+.5f} +/- {v['sem']:.5f}  t={v['t_stat']:+.1f}", flush=True)
    out[nt] = {"best_library": best, "heuristic_auc": m_heur["auc_F"],
               "grape_auc": m_g["auc_F"], "best_auc": m_b["auc_F"],
               "grape_final_F": m_g["final_F"], "best_final_F": m_b["final_F"],
               "grape_peak_rabi": g["peak_rabi"],
               "within_hw": g["within_hardware_limit"],
               "history": g["history"],
               "centres_initial": list(map(float, info["centres"])),
               "centres_final": list(map(float, g["centres"])),
               "amps_final": list(map(float, g["amps"])),
               "comparisons": comps}
    np.save(f"results/grape_wave_{nt.replace('/','')}.npy",
            np.vstack([t, g["wx"], g["wy"]]))
    json.dump(out, open("results/retune.json", "w"), indent=2, default=float)
print("\nDONE", flush=True)
