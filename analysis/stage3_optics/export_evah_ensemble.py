"""Per-draw regional SAOD integrals and per-scenario SAOD(550 nm) stacks from the 2500 archived
EVA_H production runs (read-only), plus a check against the production run table.

Usage: python export_evah_ensemble.py <raw_runs_dir> <production_run_table.csv> <out_dir>
"""
import csv
import sys
from pathlib import Path

import numpy as np

REGIONS = {"GLOBAL": (-90, 90), "NHET": (30, 90), "TROPICS": (-30, 30), "SHET": (-90, -30)}


def regional_series(saod550, lat):
    """Area-weighted (cos lat) regional mean for each time node. saod550: (time, lat)."""
    out = {}
    w = np.cos(np.deg2rad(lat))
    for name, (lo, hi) in REGIONS.items():
        m = (lat > lo) & (lat < hi)
        out[name] = (saod550[:, m] * w[m]).sum(axis=1) / w[m].sum()
    return out


def main():
    raw, table, od = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    od.mkdir(parents=True, exist_ok=True)
    with open(table, encoding="utf-8-sig", newline="") as fh:
        prod = list(csv.DictReader(fh))
    rows, maxdiff = [], {"cum_GLOBAL": 0.0, "cum_NHET": 0.0, "peak_GLOBAL": 0.0, "peak_NHET": 0.0}
    fields = {}
    for r in prod:
        f = raw / Path(r["raw_output_path"].replace("\\", "/")).name
        with np.load(f, allow_pickle=False) as z:
            wl = z["wl"]
            w = int(np.flatnonzero(np.isclose(wl, 0.55)).item())
            s = z["saod"][:, :, w]
            lat, tm = z["lat"], z["time_month"]
        assert s.shape == (37, 36) and np.allclose(np.diff(tm), 1.0)
        series = regional_series(s, lat)
        cum = {k: float(np.trapz(v, dx=1.0)) for k, v in series.items()}
        peak = {k: float(v.max()) for k, v in series.items()}
        maxdiff["cum_GLOBAL"] = max(maxdiff["cum_GLOBAL"], abs(cum["GLOBAL"] - float(r["cumulative_SAOD_550_GLOBAL"])))
        maxdiff["cum_NHET"] = max(maxdiff["cum_NHET"], abs(cum["NHET"] - float(r["cumulative_SAOD_550_NHET"])))
        maxdiff["peak_GLOBAL"] = max(maxdiff["peak_GLOBAL"], abs(peak["GLOBAL"] - float(r["peak_SAOD_550_GLOBAL"])))
        maxdiff["peak_NHET"] = max(maxdiff["peak_NHET"], abs(peak["NHET"] - float(r["peak_SAOD_550_NHET"])))
        v = float(r["VSSI_TgS"])
        asym = (cum["NHET"] - cum["SHET"]) / (cum["NHET"] + cum["SHET"])
        rows.append([r["scenario_id"], int(r["draw_index"]), v] + [cum[k] for k in REGIONS] +
                    [peak[k] for k in REGIONS] + [cum["NHET"] / v, cum["SHET"] / v, asym])
        sc = r["scenario_id"]
        fields.setdefault(sc, []).append((int(r["draw_index"]), s))
    with open(od / "evah_per_draw_regional_integrals.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["scenario_id", "draw_index", "VSSI_TgS"] + [f"I_{k}_AODmonth" for k in REGIONS] +
                    [f"peak_{k}" for k in REGIONS] + ["eta_NHET", "eta_SHET", "hemispheric_asymmetry_index"])
        wr.writerows(rows)
    for sc, items in fields.items():
        items.sort(key=lambda t: t[0])
        stack = np.stack([t[1] for t in items])            # (250, 37, 36)
        np.savez_compressed(od / f"evah_saod550_stack_{sc}.npz", saod550=stack,
                            draw_index=np.array([t[0] for t in items]), lat=lat, month_node=tm - 0.5)
    with open(od / "evah_export_checks.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["check", "max_abs_difference_vs_production_table"])
        for k, v in maxdiff.items():
            wr.writerow([k, f"{v:.3e}"])
    print("rows", len(rows), maxdiff)


if __name__ == "__main__":
    main()
