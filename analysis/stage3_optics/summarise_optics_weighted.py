"""Scenario summaries of the EVA_H optical metrics under the archived (equal) and the
corrected (Jacobian) draw weights, event ratios, and ensemble fields for plotting.

Usage: python summarise_optics_weighted.py <derived_evah_dir> <draw_weights.csv>
                                           <production_run_table.csv> <results_dir> <figdata_dir>
"""
import csv
import sys
from pathlib import Path

import numpy as np

Q = [0.05, 0.16, 0.5, 0.84, 0.95]
QN = ["q05", "q16", "median", "q84", "q95"]
REG = ["GLOBAL", "NHET", "TROPICS", "SHET"]


def wq(x, w, qs=Q):
    i = np.argsort(x)
    xs, ws = np.asarray(x)[i], np.asarray(w)[i]
    # weighted form of numpy's default (linear, type 7) quantile: for equal weights the
    # plotting positions reduce to i/(n-1), so archived numbers are reproduced exactly
    c = (np.cumsum(ws) - ws) / (ws.sum() - ws[-1])
    return np.interp(qs, c, xs)


def read(path):
    with open(path, encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def main():
    dd, wf, pt, rd, fd = map(Path, sys.argv[1:6])
    rd.mkdir(parents=True, exist_ok=True)
    fd.mkdir(parents=True, exist_ok=True)
    per = read(dd / "evah_per_draw_regional_integrals.csv")
    wts = read(wf)
    prod = {(r["scenario_id"], int(r["draw_index"])): r for r in read(pt)}
    W = {(int(r["event"]), int(r["draw_index"])): (float(r["weight_as_coded"]), float(r["weight_corrected"]))
         for r in wts}
    vssi_w = {(int(r["event"]), int(r["draw_index"])): float(r["VSSI_TgS"]) for r in wts}
    scen = sorted({r["scenario_id"] for r in per})
    metrics = [f"I_{k}_AODmonth" for k in REG] + [f"peak_{k}" for k in REG] + ["eta_NHET", "eta_SHET",
               "hemispheric_asymmetry_index"]
    out, med = [], {}
    for sc in scen:
        ev = int(sc[:3])
        rows = sorted([r for r in per if r["scenario_id"] == sc], key=lambda r: int(r["draw_index"]))
        assert len(rows) == 250
        d_idx = [int(r["draw_index"]) for r in rows]
        v = np.array([float(r["VSSI_TgS"]) for r in rows])
        assert np.allclose(v, [vssi_w[(ev, d)] for d in d_idx], atol=1e-5)   # same draws as the weight file
        data = {m: np.array([float(r[m]) for r in rows]) for m in metrics}
        data["eta_GLOBAL"] = data["I_GLOBAL_AODmonth"] / v
        data["VSSI_TgS"] = v
        p = [prod[(sc, d)] for d in d_idx]
        data["persistence_e_folding_months"] = np.array([float(x["persistence_e_folding_months"]) for x in p])
        data["peak_reff_um"] = np.array([float(x["peak_reff"]) for x in p])
        data["mean_reff_3yr_um"] = np.array([float(x["mean_reff_3yr"]) for x in p])
        assert np.allclose(data["eta_NHET"], [float(x["eta_AOD_NHET"]) for x in p], rtol=1e-12)
        for label, k in (("as_coded", 0), ("corrected", 1)):
            w = np.array([W[(ev, d)][k] for d in d_idx])
            for m, x in data.items():
                qv = wq(x, w)
                out.append([sc, ev, label, m] + [f"{q:.6g}" for q in qv])
                med[(sc, label, m)] = qv[2]
    with open(rd / "Table_optical_metrics_by_scenario.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["scenario_id", "event", "draw_weights", "metric"] + QN)
        wr.writerows(out)
    # event ratios: 536 scenario median / 540 H30 median of the same month
    rat = []
    for sc in scen:
        if not sc.startswith("536"):
            continue
        ref = "540_C15_H30_" + sc[-3:]
        for label in ("as_coded", "corrected"):
            for m in ("eta_NHET", "eta_GLOBAL", "I_NHET_AODmonth", "I_GLOBAL_AODmonth"):
                rat.append([sc, ref, label, m, f"{med[(sc, label, m)] / med[(ref, label, m)]:.4f}"])
    with open(rd / "Table_event_ratios_536_over_540.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["scenario_536", "reference_540", "draw_weights", "metric", "ratio_of_medians"])
        wr.writerows(rat)
    # ensemble fields (corrected weights) for the main scenarios
    for sc in ("536_C56_H30_JAN", "540_C15_H30_JAN"):
        ev = int(sc[:3])
        with np.load(dd / f"evah_saod550_stack_{sc}.npz", allow_pickle=False) as z:
            s, lat, node, di = z["saod550"], z["lat"], z["month_node"], z["draw_index"]
        w = np.array([W[(ev, int(d))][1] for d in di])
        flat = s.reshape(250, -1)
        qf = np.array([wq(flat[:, c], w, [0.05, 0.5, 0.95]) for c in range(flat.shape[1])])
        qf = qf.reshape(s.shape[1], s.shape[2], 3)
        for qi, name in enumerate(("q05", "median", "q95")):
            with open(fd / f"saod550_lat_time_{sc}_{name}_corrected.csv", "w", newline="", encoding="utf-8") as fh:
                wr = csv.writer(fh)
                wr.writerow(["latitude_deg_north"] + [f"m{int(m)}" for m in node])
                for j in range(len(lat)):
                    wr.writerow([lat[j]] + [f"{qf[n, j, qi]:.6g}" for n in range(len(node))])
        cw = np.cos(np.deg2rad(lat))
        bounds = {"GLOBAL": (-90, 90), "NHET": (30, 90), "TROPICS": (-30, 30), "SHET": (-90, -30)}
        with open(fd / f"saod550_regional_series_{sc}_corrected.csv", "w", newline="", encoding="utf-8") as fh:
            wr = csv.writer(fh)
            wr.writerow(["month_node", "region", "q05", "median", "q95"])
            for reg, (lo, hi) in bounds.items():
                msk = (lat > lo) & (lat < hi)
                ser = (s[:, :, msk] * cw[msk]).sum(axis=2) / cw[msk].sum()   # (250, 37)
                for n in range(len(node)):
                    qv = wq(ser[:, n], w, [0.05, 0.5, 0.95])
                    wr.writerow([int(node[n]), reg] + [f"{x:.6g}" for x in qv])
    print("scenarios", len(scen), "rows", len(out))
    for r in rat:
        if r[3] in ("eta_NHET", "I_NHET_AODmonth"):
            print(*r)


if __name__ == "__main__":
    main()
