"""Source-inversion branch table: archived MCMC summaries, quadrature (as coded) and
quadrature (corrected), with the reproduction check.

Usage: python build_branch_table.py <R1_2a_dir> <quadrature_summary.json> <out_csv>
"""
import csv
import json
import sys
from pathlib import Path

R12, QJ, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
TF2 = "TF2_NH_EXTRATROPICAL_WITH_OPPOSITE_HEMISPHERE_RULE"
MAP = {
    "536_RAW_TF2": ("_536_p3_grid_results.json", ["WAIS_VARIANT_RAW", TF2], "536 main"),
    "536_RAW_TF1": ("_536_p3_grid_results.json", ["WAIS_VARIANT_RAW", "TF1_TROPICAL_SYMMETRIC"], "536 alternative"),
    "536_RAW_TF4": ("_536_p3_grid_results.json", ["WAIS_VARIANT_RAW", "TF4_TROPICAL_CALIBRATION_UNCERTAINTY"], "536 alternative"),
    "536_ACORR_TF2": ("_536_p3_grid_results.json", ["WAIS_VARIANT_ANTARCTIC_CORRECTION_ONLY", TF2], "536 sensitivity"),
    "536_ACORR_TF1": ("_536_p3_grid_results.json", ["WAIS_VARIANT_ANTARCTIC_CORRECTION_ONLY", "TF1_TROPICAL_SYMMETRIC"], "536 sensitivity"),
    "536_ACORR_TF4": ("_536_p3_grid_results.json", ["WAIS_VARIANT_ANTARCTIC_CORRECTION_ONLY", "TF4_TROPICAL_CALIBRATION_UNCERTAINTY"], "536 sensitivity"),
    "540_TF1": ("_540_tf_p3_stress_results.json", ["TF1_MAIN_P3"], "540 main"),
    "540_TF2": ("_540_tf_p3_stress_results.json", ["TF2_COUNTERFACTUAL_P3"], "540 counterfactual"),
}


def main():
    q = json.loads(QJ.read_text(encoding="utf-8"))
    rows = []
    for key, (fname, path, role) in MAP.items():
        a = json.loads((R12 / fname).read_text(encoding="utf-8-sig"))
        for p in path:
            a = a[p]
        v = a["VSSI"]
        qa, qc = q[key]["as_coded"], q[key]["corrected"]
        rows.append([key, role,
                     round(v["median"], 3), round(v["ci68"][0], 3), round(v["ci68"][1], 3),
                     round(v["ci95"][0], 3), round(v["ci95"][1], 3),
                     round(qa["VSSI"][2], 3), round(qa["VSSI"][1], 3), round(qa["VSSI"][3], 3),
                     round(qc["VSSI"][2], 3), round(qc["VSSI"][1], 3), round(qc["VSSI"][3], 3),
                     round(qc["VSSI"][0], 3), round(qc["VSSI"][4], 3),
                     round(a["R_raw_hier"]["median"], 3), round(qa["R_raw"][2], 3),
                     round(qc["R_raw"][2], 3), round(qc["R_raw"][1], 3), round(qc["R_raw"][3], 3),
                     round(qc["R_D"][2], 3), round(qc["alpha_D"][2], 4), round(qc["alpha_D"][1], 4),
                     round(qc["alpha_D"][3], 4),
                     round(qa["VSSI"][2] - v["median"], 3), f'{qc["edge_mass_fraction"]:.1e}'])
    hdr = ["branch", "role",
           "VSSI_mcmc_archived_median", "VSSI_mcmc_q16", "VSSI_mcmc_q84", "VSSI_mcmc_q02_5", "VSSI_mcmc_q97_5",
           "VSSI_quad_as_coded_median", "VSSI_quad_as_coded_q16", "VSSI_quad_as_coded_q84",
           "VSSI_corrected_median", "VSSI_corrected_q16", "VSSI_corrected_q84",
           "VSSI_corrected_q02_5", "VSSI_corrected_q97_5",
           "R_raw_mcmc_archived_median", "R_raw_quad_as_coded_median",
           "R_raw_corrected_median", "R_raw_corrected_q16", "R_raw_corrected_q84",
           "R_D_corrected_median", "alpha_D_corrected_median", "alpha_D_corrected_q16", "alpha_D_corrected_q84",
           "check_quad_as_coded_minus_mcmc_median_TgS", "grid_edge_mass_fraction"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(hdr)
        w.writerows(rows)
    for r in rows:
        print(r[0], "mcmc", r[2], "quad_a", r[7], "corr", r[10], [r[11], r[12]], "diff", r[24])


if __name__ == "__main__":
    main()
