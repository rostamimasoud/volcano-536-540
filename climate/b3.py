"""Diagnostic comparison of optical conventions and pressure grids. Writes one new JSON."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import netCDF4
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from audit import EVENTS, PRESSURES, REF, check_year, read_fields, rows
from optics import (CUT_PA, LW_EDGES_CM, bin_source, check_moments, l47_edges, lut_at,
                    lw_spectral_tables, moments, overlap, reference_pa, transfer,
                    event_mean, time_probe)
from vertical import cap40, column, lookup, normalize, project, require, sw_fraction


def checked(path, digest):
    buf = path.read_bytes()
    require(hashlib.sha256(buf).hexdigest() == digest, "input changed: " + path.name)
    return buf


def stats(x):
    v = np.asarray(x)
    require(v.size and np.isfinite(v).all(), "invalid distribution")
    return dict(n=int(v.size), min=float(v.min()), median=float(np.median(v)), max=float(v.max()))


def change(new, old):
    require(np.all(old > 0), "undefined sensitivity")
    return stats(100. * (new-old)/old)


def wavelength_test(z, lut):
    wl, radius, ratio = (lut[k] for k in ("wl", "reff", "extrat"))
    r = z["reff"]
    q525, q550 = z["ext"][..., 2], z["ext"][..., 3]
    h525, h550 = [lut_at(wl, radius, ratio, w, r) for w in (.525, .55)]
    require(np.all(h525 > 0) and np.all(r <= 1.29), "radius or divisor")
    err = float(np.abs(q525 * h550 / h525 - q550).max())
    require(err < 1.e-12, "525-to-550 conversion differs from source")
    return {"max_abs_ext550_error_per_km": err,
            "raw_525_over_550_column_ratio": stats(q525.sum(axis=2) / q550.sum(axis=2)),
            "active_cells": int((q525 > 0).sum()),
            "active_cells_different_at_1e_12": int((np.abs(q525 - q550) > 1.e-12).sum())}


def lw_test(z, lat_map, ir, lut):
    r, q525, q550 = bin_source(z, ir["p_lim"], lat_map)
    grid = lut["reff"]
    require(np.all((grid.min() <= r) & (r <= grid.max())), "unexpected radius clipping")
    output = []
    for i, (e, s) in enumerate(lw_spectral_tables(lut)):
        scale = np.interp(r, grid, e)
        ssa = np.interp(r, grid, s)
        archived, diagnostic = q525 * scale, q550 * scale
        errors = {"ext": float(np.abs(archived - ir["ext"][i]).max()),
                  "aod": float(np.abs(archived.sum(axis=0) - ir["aod"][i]).max()),
                  "ssa": float(np.abs(ssa - ir["ssa"][i]).max())}
        require(max(errors.values()) < 1.e-12, "failed to replay LW band " + str(i+1))
        tau, alt = archived.sum(axis=0), diagnostic.sum(axis=0)
        absorb, sens = [(x*(1.-ssa)).sum(axis=0) for x in (archived, diagnostic)]
        means = {}
        for key, x, y in [("tau", tau, alt), ("absorption", absorb, sens)]:
            a, b = event_mean(x[:, :12]), event_mean(y[:, :12])
            require(a > 0, "zero area mean")
            means[key] = {"archived": a, "alternative": b, "change_pct": 100*(b/a-1)}
        lo, hi = 1.e4 / LW_EDGES_CM[i+1], 1.e4 / LW_EDGES_CM[i]
        output.append({"band": i+1, "requested_um": [lo, hi],
                       "covered_um": [max(lo, float(lut["wl"].min())), min(hi, float(lut["wl"].max()))],
                       "archive_max_abs_error": errors,
                       "area_time_mean": means,
                       "events_12_tau_pct": change(alt[:, :12], tau[:, :12]),
                       "all_37_tau_pct": change(alt, tau),
                       "events_12_absorption_pct": change(sens[:, :12], absorb[:, :12]),
                       "all_37_absorption_pct": change(sens, absorb),
                       "all_37_max_abs_tau_difference": float(np.max(abs(alt-tau)))})
    return output


def test_months(fields, before, kind):
    keys = ["ext", "ssa"] + (["asy"] if kind == "sw" else [])
    v = [np.concatenate((before[k][..., -1:], fields[k][..., :13]), axis=-1) for k in keys]
    require(all(not np.any(x[..., 0]) for x in v), "previous December is not empty")
    conservative, separate = time_probe(v, .5)
    metrics = {}
    for key, source in conservative.items():
        a, b = source.sum(axis=1), separate[key].sum(axis=1)
        delta = b-a
        metrics[key] = {}
        for label, start in (("boundary", 0), ("later", 1)):
            d = delta[..., 0:1] if start == 0 else delta[..., 1:]
            i, j, m = np.unravel_index(np.abs(d).argmax(), d.shape)
            t = start + m
            metrics[key][label] = {"interval": int(t), "band": int(i+1), "row": int(j+1),
                                   "peak_signed": float(delta[i,j,t]),
                                   "moment_interpolation": float(a[i,j,t]),
                                   "separate_interpolation": float(b[i,j,t])}
    require(np.allclose(separate["scattering"][..., 0], .5*conservative["scattering"][..., 0],
                        atol=1e-14, rtol=1e-12), "zero boundary mixture")
    return metrics


def summaries(values):
    """Largest absolute difference in fractional units, retaining its signed value and key."""
    require(values.ndim == 3 and np.isfinite(values).all(), "summary shape")
    out = {}
    for group, start, stop in (("event", 0, 12), ("following", 12, 24)):
        x = values[..., start:stop]
        b, j, t = np.unravel_index(np.abs(x).argmax(), x.shape)
        out[group] = {"peak_signed": float(x[b,j,t]), "band": int(b+1),
                      "row": int(j+1), "month": int(t+1),
                      "median_abs": float(np.median(np.abs(x)))}
    return out


def upper_fraction(edges, weights, amounts, total):
    """Fraction above 250 hPa evaluated at source resolution and by cut-aware transfer."""
    direct = np.clip(np.log(CUT_PA/edges[:-1])/np.log(edges[1:]/edges[:-1]), 0, 1)
    np.testing.assert_allclose(weights.sum(axis=0), direct, atol=1.e-12, rtol=0)
    return transfer(weights, amounts).sum(axis=0)/total


def check_vertical(fields, ps, native=None):
    """Evaluate matched support. Do not renormalize material outside a model column."""
    bounds = fields["p_lim"]
    keys = ["ext", "ssa"] + (["asy"] if "asy" in fields else [])
    values = [fields[k][:, :, :, :24].swapaxes(0, 1)[::-1] for k in keys]
    total = fields["aod"][..., :24]
    require((total > 0).all(), "expected positive event and following-year columns")
    edges = bounds[::-1]
    mid, dz = column(ps)
    target = l47_edges(ps)
    matrix = overlap(edges, target)
    errors, mapped = check_moments(matrix, moments(*values))
    split = upper_fraction(edges, overlap(edges, target, CUT_PA), values[0], total)
    midpoint = mapped[mid < CUT_PA].sum(axis=0)/total
    capped, order = cap40(bounds, values[0][::-1])
    sampled = project(values[0][::-1], order[lookup(mid, capped)])
    tau, lost = normalize(sampled, dz, total)
    require(not np.any(lost), "cap40 lost positive column")
    cap = tau[mid < CUT_PA].sum(axis=0)/total
    out = {"surface_Pa": ps, "max_abs_moment_error": errors,
           "cap40_minus_split40": summaries(cap-split),
           "mid47_minus_split40": summaries(midpoint-split)}
    if native is not None:
        top, native_tau, centre70 = native
        np.testing.assert_allclose(native_tau.sum(axis=0), total, atol=1.e-12, rtol=0)
        native_layer = transfer(overlap(top, target), native_tau)
        residual = float(np.max(np.abs(native_layer.sum(axis=0)-total)))
        require(residual < 2.e-12, "native SW support lost")
        split70 = upper_fraction(top, overlap(top, target, CUT_PA), native_tau, total)
        mid70 = native_layer[mid < CUT_PA].sum(axis=0)/total
        out.update({"max_abs_native_SW_error": residual,
                    "cap40_minus_centre70": summaries(cap-centre70),
                    "mid47_minus_centre70": summaries(midpoint-centre70),
                    "split40_minus_centre70": summaries(split-centre70),
                    "split40_minus_split70": summaries(split-split70),
                    "native_to_mid47_minus_split70": summaries(mid70-split70),
                    "split70_minus_centre70": summaries(split70-centre70)})
    return out


def native_sw(z, lat_map):
    # Same nearest-wavelength selection as the historical converter, checked against all bands.
    ext = z["ext"][:24]
    total, above = sw_fraction(z["alt"], ext, z["wl"], lat_map)
    ix = [6]*8 + [4, 2, 0, 0, 0, 6]
    values = .5*ext.transpose(2, 3, 1, 0)[::-1, ix, :, :][:, :, lat_map, :]
    np.testing.assert_allclose(values.sum(axis=0), total, atol=1.e-12, rtol=0)
    # The +/-0.25 km support is a diagnostic assumption for the 0.5 km samples.
    edges = reference_pa(np.arange(4.75, 40., .5))[::-1]
    return edges, values, above


def run(args):
    hashes = json.loads((REF / "input_sha256.json").read_text())
    mie_hash = json.loads((REF / "spectral_sources.json").read_text())["eva_Mie_lookuptables.nc"]
    with netCDF4.Dataset("mie", memory=checked(args.lut, mie_hash)) as d:
        lut = {k: np.asarray(d[k][:], dtype=float) for k in ("wl", "reff", "extrat", "ssa")}
    grid = args.grid / "08_T63_Grid_Crosswalk.csv"
    checked(grid, hashes["grid/" + grid.name])
    lat_map = [int(row["Source_Lat_Index"]) for row in sorted(rows(grid),
               key=lambda row: int(row["Target_Lat_Index"]))]
    results = {"schema": 1, "production_ready": False, "independent_LW_validation": "UNRESOLVED",
               "events": {}}
    for year, case in EVENTS.items():
        path = args.optics / (case + "_optical_state.npz")
        digest = hashes["optics/" + path.name]
        checked(path, digest)
        with np.load(path, allow_pickle=False) as d:
            z = {k: d[k] for k in ("wl", "ext", "alt", "reff")}
        record = {"case": case, "wavelength": wavelength_test(z, lut), "midpoints": {}}
        for kind in ("sw", "ir"):
            path = args.relative / (case + "_FORCING_CANDIDATE_" + kind + ".nc")
            with netCDF4.Dataset("optics", memory=checked(path, hashes["relative/" + path.name])) as d:
                require(d.source_sha256 == digest and d.case_id == case, "parent mismatch")
                fields = read_fields(d, kind, 37)
            annual = {}
            for y in (year-1, year, year+1):
                name = f"annual/{year}_H30/strat_aerosol_{kind}_{y}.nc"
                annual[name] = args.annual / name.split("/", 1)[1]
                checked(annual[name], hashes[name])
                subset = check_year(annual, hashes, case, year, kind, y, fields, "relative/" + path.name)
                if y == year-1:
                    previous = subset
            record["midpoints"][kind] = test_months(fields, previous, kind)
            native = native_sw(z, lat_map) if kind == "sw" else None
            if kind == "ir":
                record["LW"] = lw_test(z, lat_map, fields, lut)
            record[kind] = [check_vertical(fields, ps, native) for ps in PRESSURES]
        results["events"][str(year)] = record
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("relative", "optics", "grid", "lut", "annual", "report"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    require(args.report.suffix == ".json" and not args.report.exists(), "choose an unused JSON path")
    for folder in (args.relative, args.optics, args.grid, args.lut.parent, args.annual):
        require(not args.report.resolve().is_relative_to(folder.resolve()), "output inside source")
    report = json.dumps(run(args), sort_keys=True, indent=2, allow_nan=False)
    with args.report.open("x", encoding="utf-8", newline="\n") as f:
        f.write(report + "\n")
    print("B3 offline diagnostics complete. Independent LW validation and production are pending.")
