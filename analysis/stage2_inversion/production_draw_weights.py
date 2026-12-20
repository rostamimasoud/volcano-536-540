"""Importance weights that carry the Jacobian correction to the 250 EVA_H production draws.

The 250 draws per event are an equal-weight stratified subsample of the as-coded posterior
chain (stratum k = as-coded VSSI quantiles [k/250, (k+1)/250), draw at rank (k+0.5)/250).
The corrected target differs from the as-coded one by the factor R_raw * VSSI
(log target + u + x). The weight of stratum k under the corrected posterior is the
normalised sum of R_raw * VSSI over the chain samples that fall in that stratum.

Usage: python production_draw_weights.py <posterior_samples_dir> <launch_gate_dir> <out_dir>
"""
import csv
import sys
from pathlib import Path

import numpy as np

FILES = {536: "06_PATCH_536_VSSI_Production_Draws_TRUECHAIN.csv",
         540: "07_PATCH_540_VSSI_Production_Draws_TRUECHAIN.csv"}


def wquant(x, w, qs):
    i = np.argsort(x)
    c = np.cumsum(w[i])
    c /= c[-1]
    return [float(np.interp(q, c, x[i])) for q in qs]


def main():
    ps, lg, od = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    od.mkdir(parents=True, exist_ok=True)
    rows, summary = [], []
    for ev, fname in FILES.items():
        with np.load(ps / f"{ev}_combined_chain.npz", allow_pickle=False) as z:
            v, r = np.asarray(z["VSSI_TgS"], float), np.asarray(z["R_raw"], float)
        with open(lg / fname, encoding="utf-8-sig", newline="") as fh:
            draws = list(csv.DictReader(fh))
        n = len(draws)
        assert n == 250
        lw = np.log(v) + np.log(r)
        iw = np.exp(lw - lw.max())
        iw /= iw.sum()
        ess = 1.0 / np.sum(iw ** 2)
        edges = np.quantile(v, np.arange(n + 1) / n)
        edges[0], edges[-1] = -np.inf, np.inf
        k = np.clip(np.searchsorted(edges, v, side="right") - 1, 0, n - 1)
        W = np.bincount(k, weights=iw, minlength=n)
        dv = np.array([float(d["VSSI_TgS"]) for d in draws])
        ranks = np.array([float(d["quantile_rank"]) for d in draws])
        assert np.allclose(ranks, (np.arange(n) + 0.5) / n, atol=1e-6)
        inside = np.all((dv >= edges[:-1]) & (dv <= edges[1:]))
        for i, d in enumerate(draws):
            rows.append([ev, i, d["source_chain_index"], dv[i], d["R_raw"], 1.0 / n, W[i]])
        q = [0.025, 0.16, 0.5, 0.84, 0.975]
        summary.append([ev, round(ess), inside, *np.round(wquant(dv, np.full(n, 1 / n), q), 3),
                        *np.round(wquant(dv, W, q), 3), *np.round(wquant(v, iw, q), 3),
                        round(W.max() * n, 3), round(W.min() * n, 3)])
        print(ev, "ESS", round(ess), "draws inside strata", inside, "W*n range", W.min() * n, W.max() * n)
    with open(od / "production_draw_weights.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["event", "draw_index", "source_chain_index", "VSSI_TgS", "R_raw",
                    "weight_as_coded", "weight_corrected"])
        w.writerows(rows)
    with open(od / "production_draw_weights_checks.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["event", "chain_importance_ESS", "draws_inside_their_strata"] +
                   [f"draws_as_coded_{s}" for s in ("q02_5", "q16", "median", "q84", "q97_5")] +
                   [f"draws_corrected_{s}" for s in ("q02_5", "q16", "median", "q84", "q97_5")] +
                   [f"chain_corrected_{s}" for s in ("q02_5", "q16", "median", "q84", "q97_5")] +
                   ["max_weight_ratio", "min_weight_ratio"])
        w.writerows(summary)


if __name__ == "__main__":
    main()
