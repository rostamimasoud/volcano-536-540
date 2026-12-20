"""Load and check the deposition, mass and density tables."""
import argparse
import csv
import json
import importlib.util
from pathlib import Path
import sys

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("paper1_style", HERE / "paper1_style.py")
S = importlib.util.module_from_spec(spec)
spec.loader.exec_module(S)
from matplotlib import colors, ticker, patheffects
import warnings

from matplotlib.transforms import blended_transform_factory

FILES = ("fig2_deposition.csv", "fig2c_sulfur_intervals_corrected.csv",
         "joint_density_536_RAW_TF2_corrected.csv", "joint_density_540_TF1_corrected.csv",
         "joint_density_credible_levels.csv", "vssi_marginal_densities.csv")
BRANCH = {"536": "536_RAW_TF2", "540": "540_TF1"}
STEM = "Paper1_Fig2_DepositionSulfur_v1"
DPI = 600
check = S.check


def load(folder):
    hashes = S.validate_inputs(folder, FILES)
    core = S.records(folder / FILES[0])
    intervals = S.records(folder / FILES[1])
    levels = S.records(folder / FILES[4])
    vd = S.records(folder / FILES[5])
    info = {"input_sha256": hashes, "core_rows": len(core), "branches_and_catalogue": {},
            "posteriors": {}, "observed_ranges_with_uncertainty": {}}
    check(len(core) == 13 and len(intervals) == 7, "Incorrect data counts")
    names = sorted({(int(r["Display_Order"]), r["Core"]) for r in core})
    check([k for k, _ in names] == list(range(1, 9)), "Unexpected core order")
    grid = {}
    for event, key in BRANCH.items():
        measured = [r for r in core if r["Event"] == event]
        missing = [name for _, name in names if name not in [r["Core"] for r in measured]]
        check(missing == (["DML05", "DML07", "Law Dome"] if event == "536" else []),
              "Unexpected missing core")
        check(len(measured) == len(set(r["Core"] for r in measured)), "Duplicate measurement")
        ext = [float(r["Value"]) + sign * float(r["Uncertainty"]) for r in measured for sign in (-1, 1)]
        check(0 <= min(ext) <= max(ext) <= 120, "Deposition error bar outside axis")
        info["observed_ranges_with_uncertainty"][event] = [min(ext), max(ext)]
        check(all((int(r["Display_Order"]) <= 4) == (r["Hemisphere"] == "Greenland")
                  and float(r["Uncertainty"]) > 0 for r in measured), "Core group or error")
        with (folder / FILES[2 if event == "536" else 3]).open(encoding="utf-8-sig", newline="") as f:
            header, *rows = list(csv.reader(f))
        R = np.array([float(r[0]) for r in rows])
        V = np.asarray(header[1:], dtype=float)
        Z = np.array([r[1:] for r in rows], dtype=float).T
        check(Z.shape == (len(V), len(R)) and np.isfinite(Z).all() and Z.min() >= 0, "Density grid")
        check(not np.any(R <= 0) and np.all(np.diff(R) > 0) and np.all(np.diff(V) > 0), "Grid axis")
        rlim, vlim = ((2, 60), (16, 32)) if event == "536" else ((1.3, 2.9), (29, 41))
        check(rlim[0] <= R[0] < R[-1] <= rlim[1] and vlim[0] <= V[0] < V[-1] <= vlim[1],
              "Unexpected joint grid extent")
        row, = [r for r in levels if r["branch"] == key and r["prior_implementation"] == "corrected"]
        l68, l95 = (float(row[f"density_level_{p}pct"]) for p in (68, 95))
        edge = max(Z[[0, -1], :].max(), Z[:, [0, -1]].max())
        check(edge < l95 < l68 < Z.max(), "Contour clipping risk")
        marginal = np.array([[r["VSSI_TgS"], r[key + "_quadrature_corrected"],
                              r[key + "_mcmc_archived"]] for r in vd], dtype=float)
        check(np.isfinite(marginal).all() and np.all(np.diff(marginal[:, 0]) > 0)
              and np.min(marginal[:, 1:]) >= 0, "Marginal grid")
        part = marginal[(marginal[:, 0] >= vlim[0]) & (marginal[:, 0] <= vlim[1])]
        check(tuple(part[[0, -1], 0]) == vlim and part[:, 1:].max() < 0.25, "Marginal coverage")
        grid[event] = (R, V, Z, l68, l95, part, rlim, vlim)
        info["posteriors"][event] = dict(branch=key, prior="corrected", shape_V_by_R=list(Z.shape),
            R_range=[R.min(), R.max()], V_range=[V.min(), V.max()], density_per="dlnR_raw dlnV",
            peak=Z.max(), threshold_68=l68, threshold_95=l95, edge_max=edge,
            marginals_input=len(vd), marginals_displayed=len(part), marginal_axis_TgS=vlim,
            original_axis_TgS=[marginal[0, 0], marginal[-1, 0]])
    expected = {"536 main TF2": 22.50, "536 alternative TF1": 36.93,
                "536 alternative TF4": 36.68, "540 main TF1": 34.79,
                "540 counterfactual TF2": 24.90, "536 catalog v2/v4": 18.81, "540 catalog v2/v4": 31.85}
    check(set(r["label"] for r in intervals) == expected.keys(), "Unexpected sulfur branch")
    for row in intervals:
        label, m = row["label"], float(row["median_TgS"])
        check(round(m, 2) == expected[label] and label.startswith(row["event"]), label)
        lo, hi = float(row["q16"]), float(row["q84"])
        if row["role"] == "catalog":
            sigma = 6.94 if row["event"] == "536" else 7.73
            check(not row["q02_5"] and not row["q97_5"] and np.allclose([m-lo, hi-m], sigma),
                  "Catalogue uncertainty")
            data = dict(value=m, sigma=sigma)
        else:
            outer = [float(row["q02_5"]), float(row["q97_5"])]
            check(0 <= outer[0] < lo < m < hi < outer[1] <= 55, "Posterior order")
            check(row["role"] == ("primary" if "main" in label else "alternative"), "Branch role")
            data = dict(median=m, interval68=[lo, hi], interval95=outer)
        info["branches_and_catalogue"][label] = data
    return names, core, intervals, grid, info
