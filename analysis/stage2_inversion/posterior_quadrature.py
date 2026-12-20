"""Deterministic posterior for the Phase 2 source inversion, with and without the
change-of-variables term, by grid quadrature (no MCMC).

Model (rp_r1_1_common.py / rp_r1_1_mcmc.py, R1.2a configuration):
  u = ln R_raw, x = ln VSSI  (TF4 adds a = ln L_G, b = ln L_A)
  alpha_D = R L_G / (R L_G + L_A)
  f_G = 3 VSSI alpha_D / L_G,  f_A = 3 VSSI (1 - alpha_D) / L_A
  ln y_i ~ N(ln f_hemi(i) + delta_i, s_i^2),  s_i = sigma_i / y_i
  delta_i ~ N(0, tau^2), tau = 0.10   -> integrated analytically:
  ln y_i ~ N(ln f_hemi(i), s_i^2 + tau^2)
Priors (intended, in sampling coordinates):
  u ~ N(0, 1.5^2),  x ~ N(ln 10, 1.5^2)  (P3_BROAD),  a, b ~ N(0, 0.15^2) for TF4
As coded: the natural-scale log-normal density was used in log coordinates, which adds
  -u - x  to the log target (missing Jacobian).

Usage: python posterior_quadrature.py <out_dir>
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

CORES = {
    536: {"Greenland": [("NEEM", 101.5, 5.8), ("Dye3", 104.0, 5.0), ("GRIP", 101.0, 3.0), ("NGRIP", 97.0, 3.0)],
          "Antarctic": [("WAIS", 8.3, 3.5)]},
    540: {"Greenland": [("NEEM", 66.1, 4.0), ("Dye3", 100.0, 7.0), ("GRIP", 61.0, 4.0), ("NGRIP", 57.0, 4.0)],
          "Antarctic": [("WAIS", 33.1, 4.9), ("DML05", 29.2, 6.3), ("DML07", 43.9, 15.6), ("LawDome", 37.0, 1.9)]},
}
WAIS_536_CORRECTED = (6.2, 2.8)
TAU = 0.10
S_PRIOR = 1.5
TF4_SIGMA = 0.15
BRANCHES = [
    # (key, event, antarctic variant, TF, L_G, L_A)
    ("536_RAW_TF2", 536, "RAW", "TF2", 0.57, 1.0),
    ("536_RAW_TF1", 536, "RAW", "TF1", 1.0, 1.0),
    ("536_RAW_TF4", 536, "RAW", "TF4", None, None),
    ("536_ACORR_TF2", 536, "ACORR", "TF2", 0.57, 1.0),
    ("536_ACORR_TF1", 536, "ACORR", "TF1", 1.0, 1.0),
    ("536_ACORR_TF4", 536, "ACORR", "TF4", None, None),
    ("540_TF1", 540, "RAW", "TF1", 1.0, 1.0),
    ("540_TF2", 540, "RAW", "TF2", 0.57, 1.0),
]
U = np.linspace(np.log(0.2), np.log(400.0), 1401)
X = np.linspace(np.log(8.0), np.log(90.0), 1201)
AB = np.linspace(-4 * TF4_SIGMA, 4 * TF4_SIGMA, 21)
LNRD_EDGES = np.arange(np.log(0.05), np.log(2000.0), 0.002)


def observations(event, variant):
    obs = [("G", y, s) for _, y, s in CORES[event]["Greenland"]]
    if event == 536 and variant == "ACORR":
        obs.append(("A", *WAIS_536_CORRECTED))
    else:
        obs += [("A", y, s) for _, y, s in CORES[event]["Antarctic"]]
    return obs


def loglik(uu, xx, LG, LA, obs):
    R, V = np.exp(uu), np.exp(xx)
    alpha = R * LG / (R * LG + LA)
    lnfG = np.log(3 * V * alpha / LG)
    lnfA = np.log(3 * V * (1 - alpha) / LA)
    ll = 0.0
    for hemi, y, s in obs:
        var = (s / y) ** 2 + TAU ** 2
        ll = ll - 0.5 * (np.log(y) - (lnfG if hemi == "G" else lnfA)) ** 2 / var
    return ll


def logprior(uu, xx, coded):
    lp = -0.5 * (uu / S_PRIOR) ** 2 - 0.5 * ((xx - np.log(10.0)) / S_PRIOR) ** 2
    return lp - uu - xx if coded else lp


def posterior_grid(event, variant, tf, LG, LA, coded):
    uu, xx = np.meshgrid(U, X, indexing="ij")
    obs = observations(event, variant)
    if tf != "TF4":
        lp = loglik(uu, xx, LG, LA, obs) + logprior(uu, xx, coded)
        p = np.exp(lp - lp.max())
        rd = np.exp(uu) * LG / LA
        return p, {"R_D_weights": None, "LG": LG, "LA": LA}, rd
    # TF4: integrate a = ln L_G, b = ln L_A on a grid. Keep the (u, x) marginal and a
    # histogram of ln R_D = u + a - b (R_D needs the sampled L values).
    ref = loglik(uu, xx, 1.0, 1.0, obs) + logprior(uu, xx, coded)
    m = ref.max() + 5.0
    p = np.zeros_like(uu)
    hist = np.zeros(len(LNRD_EDGES) - 1)
    u_flat = uu.ravel()
    for a in AB:
        for b in AB:
            lp = loglik(uu, xx, np.exp(a), np.exp(b), obs) + logprior(uu, xx, coded) \
                 - 0.5 * (a / TF4_SIGMA) ** 2 - 0.5 * (b / TF4_SIGMA) ** 2
            pab = np.exp(lp - m)
            p += pab
            hist += np.histogram(u_flat + a - b, bins=LNRD_EDGES, weights=pab.ravel())[0]
    return p, {"lnrd_hist": hist}, None


def wquant(values, weights, qs):
    i = np.argsort(values, axis=None)
    v, w = values.ravel()[i], weights.ravel()[i]
    c = np.cumsum(w)
    c /= c[-1]
    return [float(np.interp(q, c, v)) for q in qs]


QS = [0.025, 0.16, 0.5, 0.84, 0.975]


def marginal_quantiles(grid, pm, qs):
    """Quantiles of a 1-D marginal on a uniform log grid; each node carries the mass of
    the cell centred on it, and the CDF is linear within cells."""
    h = grid[1] - grid[0]
    edges = np.concatenate([[grid[0] - h / 2], grid + h / 2])
    cdf = np.concatenate([[0.0], np.cumsum(pm)]) / pm.sum()
    return [float(np.exp(np.interp(q, cdf, edges))) for q in qs]


def summarise(p, info, rd, uu, xx, LG=None, LA=None):
    out = {"VSSI": marginal_quantiles(X, p.sum(axis=0), QS),
           "R_raw": marginal_quantiles(U, p.sum(axis=1), QS)}
    if rd is not None:
        out["R_D"] = [r * LG / LA for r in out["R_raw"]]
        out["alpha_D"] = [r / (1 + r) for r in out["R_D"]]
    else:
        centers = 0.5 * (LNRD_EDGES[1:] + LNRD_EDGES[:-1])
        lnq = wquant(centers, info["lnrd_hist"], QS)
        out["R_D"] = [float(np.exp(v)) for v in lnq]
        out["alpha_D"] = [float(np.exp(v) / (1 + np.exp(v))) for v in lnq]
    return out


def main():
    od = Path(sys.argv[1])
    od.mkdir(parents=True, exist_ok=True)
    uu, xx = np.meshgrid(U, X, indexing="ij")
    res, rows = {}, []
    for key, ev, var, tf, LG, LA in BRANCHES:
        res[key] = {}
        for label, coded in (("as_coded", True), ("corrected", False)):
            p, info, rd = posterior_grid(ev, var, tf, LG, LA, coded)
            # grid adequacy: mass on the outer frame
            edge = (p[0].sum() + p[-1].sum() + p[:, 0].sum() + p[:, -1].sum()) / p.sum()
            s = summarise(p, info, rd, uu, xx, LG, LA)
            s["edge_mass_fraction"] = float(edge)
            res[key][label] = s
            rows.append([key, label] + [round(v, 4) for v in s["VSSI"]] + [round(v, 4) for v in s["R_raw"]]
                        + [round(v, 4) for v in s["R_D"]] + [round(v, 5) for v in s["alpha_D"]] + [f"{edge:.1e}"])
            if key in ("536_RAW_TF2", "540_TF1"):
                pm = p / p.sum()
                np.savez_compressed(od / f"{key}_{label}_posterior_grid.npz", ln_R_raw=U, ln_VSSI=X, prob=pm)
            print(key, label, "VSSI", np.round(s["VSSI"], 2), "R_raw", np.round(s["R_raw"], 3), f"edge {edge:.1e}")
    (od / "posterior_quadrature_summary.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    with open(od / "posterior_quadrature_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        hdr = ["branch", "prior_implementation"]
        for v in ("VSSI_TgS", "R_raw", "R_D", "alpha_D"):
            hdr += [f"{v}_{q}" for q in ("q02_5", "q16", "median", "q84", "q97_5")]
        w.writerow(hdr + ["grid_edge_mass_fraction"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
