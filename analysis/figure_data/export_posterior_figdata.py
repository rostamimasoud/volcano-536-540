"""Plot-ready posterior data for the source-sulfur figures: joint (R_raw, VSSI) densities with
credible-region levels, marginal densities (archived MCMC, quadrature as coded, quadrature
corrected) and the intended and as-coded prior densities.

Usage: python export_posterior_figdata.py <jacobian_correction_dir> <posterior_samples_dir> <out_dir>
"""
import csv
import sys
from pathlib import Path

import numpy as np

CROP = {"536_RAW_TF2": ((2.0, 60.0), (16.0, 32.0)), "540_TF1": ((1.3, 2.9), (29.0, 41.0))}
EVENT = {"536_RAW_TF2": 536, "540_TF1": 540}
S, MU = 1.5, np.log(10.0)


def levels(p, masses=(0.68, 0.95)):
    """Density thresholds whose super-level sets contain the given probability mass."""
    flat = np.sort(p.ravel())[::-1]
    c = np.cumsum(flat) / flat.sum()
    return [float(flat[np.searchsorted(c, m)]) for m in masses]


def main():
    jd, ps, od = map(Path, sys.argv[1:4])
    od.mkdir(parents=True, exist_ok=True)
    lvl_rows, marg = [], {}
    for key, ((r0, r1), (v0, v1)) in CROP.items():
        for label in ("as_coded", "corrected"):
            with np.load(jd / f"{key}_{label}_posterior_grid.npz", allow_pickle=False) as z:
                U, X, p = z["ln_R_raw"], z["ln_VSSI"], z["prob"]
            du, dx = U[1] - U[0], X[1] - X[0]
            dens = p / (du * dx)                       # density per unit ln R per unit ln V
            l68, l95 = levels(p)
            lvl_rows.append([key, label, l68 / (du * dx), l95 / (du * dx)])
            iu = np.flatnonzero((U >= np.log(r0)) & (U <= np.log(r1)))[::3]
            ix = np.flatnonzero((X >= np.log(v0)) & (X <= np.log(v1)))[::2]
            with open(od / f"joint_density_{key}_{label}.csv", "w", newline="", encoding="utf-8") as fh:
                w = csv.writer(fh)
                w.writerow(["R_raw \\ VSSI_TgS"] + [f"{np.exp(X[j]):.4f}" for j in ix])
                for i in iu:
                    w.writerow([f"{np.exp(U[i]):.4f}"] + [f"{dens[i, j]:.5g}" for j in ix])
            mv = p.sum(axis=0) / dx / np.exp(X)        # density per Tg S
            mr = p.sum(axis=1) / du / np.exp(U)        # density per unit R_raw
            marg[(key, label)] = (np.exp(X), mv, np.exp(U), mr)
    with open(od / "joint_density_credible_levels.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["branch", "prior_implementation", "density_level_68pct", "density_level_95pct"])
        w.writerows(lvl_rows)
    vgrid = np.arange(0.5, 60.0001, 0.1)
    rgrid = np.exp(np.arange(np.log(0.01), np.log(200.0), 0.01))
    with open(od / "vssi_marginal_densities.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        cols = ["VSSI_TgS", "prior_intended", "prior_as_coded"]
        for key in CROP:
            cols += [f"{key}_mcmc_archived", f"{key}_quadrature_as_coded", f"{key}_quadrature_corrected"]
        w.writerow(cols)
        hist = {}
        for key, ev in EVENT.items():
            with np.load(ps / f"{ev}_combined_chain.npz", allow_pickle=False) as z:
                v = np.asarray(z["VSSI_TgS"], float)
            edges = np.concatenate([vgrid - 0.05, [vgrid[-1] + 0.05]])
            hist[key] = np.histogram(v, bins=edges)[0] / (v.size * 0.1)
        pi = np.exp(-0.5 * ((np.log(vgrid) - MU) / S) ** 2) / (vgrid * S * np.sqrt(2 * np.pi))
        pa = np.exp(-0.5 * ((np.log(vgrid) - (MU - S ** 2)) / S) ** 2) / (vgrid * S * np.sqrt(2 * np.pi))
        cols_data = [pi, pa]
        for key in CROP:
            cols_data.append(hist[key])
            for label in ("as_coded", "corrected"):
                xv, mv, _, _ = marg[(key, label)]
                cols_data.append(np.interp(vgrid, xv, mv, left=0, right=0))
        for i, v in enumerate(vgrid):
            w.writerow([f"{v:.2f}"] + [f"{c[i]:.6g}" for c in cols_data])
    with open(od / "rraw_prior_densities.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["R_raw", "prior_intended", "prior_as_coded"])
        for r in rgrid:
            a = np.exp(-0.5 * (np.log(r) / S) ** 2) / (r * S * np.sqrt(2 * np.pi))
            b = np.exp(-0.5 * ((np.log(r) + S ** 2) / S) ** 2) / (r * S * np.sqrt(2 * np.pi))
            w.writerow([f"{r:.5g}", f"{a:.6g}", f"{b:.6g}"])
    print("done", lvl_rows)


if __name__ == "__main__":
    main()
