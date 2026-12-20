"""Read-only replay of archived inputs. Output is a diagnostic report, never a forcing file."""
import argparse
import csv
import hashlib
import json
import re
import sys
from pathlib import Path

import netCDF4
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_tables import ArchivedTables
from vertical import (cap40, column, interval_reference, lookup, normalize, project,
                      require, sw_fraction)

REF = HERE / "reference"
EVENTS = {536: "536_C56_H30_P50", 540: "540_C15_H30_P50"}
PRESSURES = (101325, 70000, 45000)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def read_archive(args):
    registry = json.loads((REF / "input_sha256.json").read_text())
    files = {}
    for name, digest in registry.items():
        base, tail = name.split("/", 1)
        directory = getattr(args, base).resolve()
        p = (directory / tail).resolve()
        require(p.is_relative_to(directory), "path outside input root")
        with p.open("rb") as f:
            require(hashlib.file_digest(f, "sha256").hexdigest() == digest, "changed " + name)
        files[name] = p
    require(len(files) == 26, "input inventory")
    return files, registry


def read_fields(ds, kind, ntime):
    dims = {"aod": ("nwl", "lat", "time"), "ext": ("nwl", "mlev", "lat", "time"),
            "lat": ("lat",), "p_lim": ("ilev",), "time": ("time",)}
    dims["ssa"] = dims["ext"]
    if kind == "sw":
        dims["asy"] = dims["ext"]
    expected = dict(nwl=14 if kind == "sw" else 16, lat=96, time=ntime, mlev=40, ilev=41)
    require({k: len(v) for k, v in ds.dimensions.items()} == expected, "NetCDF dimensions")
    result = {}
    for key, axes in dims.items():
        require(ds[key].dimensions == axes, "dimension order " + key)
        v = ds[key][:]
        require(not np.ma.is_masked(v) and np.isfinite(v).all(), "missing " + key)
        result[key] = np.asarray(v)
    require(np.all(result["aod"] >= 0) and np.all(result["ext"] >= 0), "negative optics")
    require(np.all((0 <= result["ssa"]) & (result["ssa"] <= 1)), "invalid SSA")
    if kind == "sw":
        require(np.all(np.abs(result["asy"]) <= 1), "invalid asymmetry")
    require(str(ds.NOT_FINAL_PRODUCTION_FORCING).lower() == "true", "unexpected archive label")
    return result


def check_config(files, event):
    def parse(suffix):
        path = files[f"annual/{event}_H30/namelist.echam{suffix}"]
        pairs = re.findall(r"(?m)^\s*(\w+)\s*=\s*([^\n!]+)", path.read_text())
        values = {k: v.strip() for k, v in pairs}
        require(len(values) == len(pairs), "duplicate namelist key")
        return values
    run, ctrl = parse(""), parse(".CONTROL_IAERO9")
    require(run.keys() == ctrl.keys() and {k for k in run if run[k] != ctrl[k]} ==
            {"IAERO", "L_VOLC", "OUT_EXPNAME"}, "unexpected pair difference")
    require((run["IAERO"], ctrl["IAERO"], run["L_VOLC"], ctrl["L_VOLC"]) ==
            ("8", "9", ".TRUE.", ".FALSE."), "aerosol switches")
    require(run["DT_START"] == f"{event},1,1,0,0,0", "start date")
    return {"time_step_s": int(run["DELTA_TIME"]), "steps": int(run["NO_STEPS"]),
            "namelist_only": True, "restart_equivalence": "UNVERIFIED"}


def check_source(files, event, case, lat_map, lat):
    metadata = json.loads(files["optics/_targeted_recovery_results.json"].read_text("utf-8-sig"))
    item, = [r for r in metadata if r["case_id"] == case]
    scenario = case.replace("_P50", "_JAN")
    require(item["source_run_id"] == scenario + "_D125", "draw label")
    t08 = rows(HERE.parent / "data/tables/Table_per_simulation_metrics.csv")
    row, = [r for r in t08 if r["scenario_id"] == scenario and r["draw_index"] == "125"]
    with np.load(files[f"optics/{case}_optical_state.npz"], allow_pickle=False) as z:
        require(np.array_equal(z["time_month"], np.arange(37) + .5), "optical time")
        require(np.array_equal(z["lat"], np.arange(-87.5, 90., 5.)), "source latitudes")
        require(np.array_equal(lat_map, np.abs(lat[:, None] - z["lat"]).argmin(axis=1)),
                "grid crosswalk")
        mass = float(z["inmass"].sum())
        require(abs(mass - item["VSSI_TgS"]) < 1e-9 and
                abs(mass - float(row["VSSI_TgS"])) < 1e-9, "injection mass")
        require(np.allclose(z["ext"].sum(axis=2) * .5, z["saod"], rtol=1e-12, atol=1e-14),
                "extinction to optical depth")
        total, upper = sw_fraction(z["alt"], z["ext"], z["wl"], lat_map)
    return {"event": event, "draw": item["source_run_id"], "injected_TgS": round(mass, 6),
            "pair": check_config(files, event)}, total, upper


def check_year(files, registry, case, event, kind, year, original, parent):
    name = f"annual/{event}_H30/strat_aerosol_{kind}_{year}.nc"
    with netCDF4.Dataset("annual", memory=files[name].read_bytes()) as ds:
        require(ds.case_id == case and int(ds.event_year_CE) == event
                and int(ds.packaged_calendar_year) == year, "year metadata")
        require(ds.source_file_sha256 == registry[parent], "parent hash")
        annual = read_fields(ds, kind, 12)
    require(np.array_equal(annual["time"], np.arange(1, 13)), "calendar slots")
    for key, values in annual.items():
        if key in ("p_lim", "lat"):
            require(np.array_equal(values, original[key]), "changed coordinate " + key)
        elif key != "time":
            offset = (year - event) * 12
            if year < event:
                require(not np.any(values), "nonzero before event " + key)
            else:
                require(np.array_equal(values, original[key][..., offset:offset+12]),
                        "packaging changed " + key)
    return annual


def replay(annual, ps, source_fraction, event, year, kind, physical_lat, diagnostics):
    mid, dz = column(ps)
    e = annual["ext"].swapaxes(0, 1)
    aod, edges = annual["aod"], annual["p_lim"]
    # Test all bands, latitude rows and months. Never weight these counts as a global mean.
    positive = aod > 0
    count = int(positive.sum())
    raw = lookup(mid, edges)
    direct = interval_reference(mid, edges)
    new_edges, source = cap40(edges, e)
    candidate = source[lookup(mid, new_edges)]
    require(np.array_equal(project(e, candidate), project(e, direct)), "cap and physical bin disagree")
    plain = 39 - lookup(mid, edges[::-1])
    first = np.flatnonzero(raw == 39)
    result = dict(event=event, year=year, spectral=kind, pressure_Pa=ps, positive=count,
                  first_L47_on_bin40=int(first[0]+1) if first.size else None)
    for name, idx in [("archive", raw), ("reverse_only", plain), ("cap40", candidate)]:
        tau, lost = normalize(project(e, idx), dz, aod)
        surviving = positive & ~lost
        diff = np.abs(tau.sum(axis=0) - aod)
        require(not np.any(diff[~lost] > 1e-12), "column closure")
        above = np.divide(tau[mid < 25000].sum(axis=0), aod, out=np.zeros_like(aod), where=surviving)
        top = tau[mid <= edges[-1]].sum(axis=0)
        stats = {"lost": int(lost.sum()), "nonzero_above_source_top": int((top > 0).sum()),
                 "surviving_columns_with_any_tau_above_250hPa": int((above > 0).sum())}
        if surviving.any():
            stats["max_closure_error"] = float(diff[surviving].max())
            stats["fraction_above_250hPa_range"] = [float(f(above[surviving])) for f in (np.min, np.max)]
            if kind == "sw":
                error = np.abs(above - source_fraction)
                stats["max_absolute_SW_fraction_error"] = float(error[surviving].max())
                if name == "cap40":
                    b, j, m = np.unravel_index(np.argmax(np.where(surviving, error, -1)), error.shape)
                    stats["worst_SW"] = {"band": int(b+1), "row": int(j+1), "month": int(m+1),
                        "file_aod": float(aod[b,j,m]), "source_fraction": float(source_fraction[b,j,m]),
                        "replay_fraction": float(above[b,j,m])}
        result[name] = stats
        if name == "cap40":
            require(not np.any(lost) and not np.any(top), "cap40 lost or extrapolated extinction")
        if year == event and kind == "sw" and ps != 45000 and name in ("archive", "cap40"):
            j = int(aod[:, :, 6].mean(axis=0).argmax())
            for band in (0, 9):
                diagnostics.append(dict(event=event, surface_Pa=ps, band=band+1, month=7, row=j+1,
                    file_lat_deg=float(annual["lat"][j]), grid_lat_deg=float(physical_lat[j]),
                    variant=name, aod=float(aod[band,j,6]),
                    fraction_above_250hPa=float(above[band,j,6]),
                    source_fraction=float(source_fraction[band,j,6])))
    return result


def run(args):
    files, registry = read_archive(args)
    comparisons = ArchivedTables(args.tables)
    crosswalk = sorted(rows(files["grid/08_T63_Grid_Crosswalk.csv"]), key=lambda r: int(r["Target_Lat_Index"]))
    require([int(r["Target_Lat_Index"]) for r in crosswalk] == list(range(96)), "grid indices")
    lat = np.array([float(r["Target_Lat"]) for r in crosswalk])
    gauss = np.degrees(np.arcsin(np.polynomial.legendre.leggauss(96)[0][::-1]))
    require(np.allclose(gauss, lat, atol=5.1e-7, rtol=0), "T63 latitude values")
    lat_map = np.array([int(r["Source_Lat_Index"]) for r in crosswalk])
    result = {"schema": 1, "status": "ARCHIVED_PLACEMENT_FAILED", "production_ready": False,
              "method": "monthly static L47, uniform temperature, extinction only",
              "cases": [], "tests": [], "july": []}
    edges = None
    for event, case in EVENTS.items():
        record, total, above = check_source(files, event, case, lat_map, lat)
        result["cases"].append(record)
        for kind in ("sw", "ir"):
            parent = f"relative/{case}_FORCING_CANDIDATE_{kind}.nc"
            with netCDF4.Dataset("relative", memory=files[parent].read_bytes()) as ds:
                require(ds.case_id == case and ds.source_sha256 ==
                        registry[f"optics/{case}_optical_state.npz"], "source identity")
                require(ds["p_lim"].units == "Pa" and ds["ext"].units == "1", "parent units")
                original = read_fields(ds, kind, 37)
            require(np.array_equal(original["time"], np.arange(37) + .5), "relative time")
            require(np.all(np.diff(original["lat"]) > 0) and np.all(np.diff(lat) < 0), "lat orientation")
            if edges is None:
                edges = original["p_lim"]
            require(np.array_equal(original["p_lim"], edges), "inconsistent shared bounds")
            err = float(np.abs(original["ext"].sum(axis=1) - original["aod"]).max())
            require(err <= 1e-12, "bin integral mismatch")
            record[kind + "_max_bin_sum_error"] = err
            if kind == "sw":
                residual = float(np.abs(original["aod"] - total).max())
                require(residual <= 1e-12, "SW source remapping")
                record["SW_max_source_column_error"] = residual
            for year in (event-1, event, event+1):
                annual = check_year(files, registry, case, event, kind, year, original, parent)
                comparisons.compare(annual, event, year, kind)
                start = 12 * (year - event)
                target = above[..., start:start+12] if year >= event else None
                for ps in PRESSURES:
                    result["tests"].append(replay(annual, ps, target, event, year, kind, lat, result["july"]))
    require(len(result["tests"]) == 36 and len(result["july"]) == 16, "incomplete coverage")
    require(all(r["archive"]["surviving_columns_with_any_tau_above_250hPa"] == 0
                for r in result["tests"]), "unexpected archive placement")
    result["historical_rows_checked"] = comparisons.finish()
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("annual", "relative", "optics", "grid", "tables", "report"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    require(not args.report.exists() and args.report.suffix == ".json", "use a fresh JSON report")
    for directory in (args.annual, args.relative, args.optics, args.grid, args.tables):
        require(not args.report.resolve().is_relative_to(directory.resolve()), "output inside inputs")
    data = run(args)
    with args.report.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, indent=2, sort_keys=True, allow_nan=False)
        f.write("\n")
    print("Archive replay completed. Vertical placement failed. No production approval.")
