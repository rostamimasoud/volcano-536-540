"""Create the two B3 review tables or verify the repository snapshot. Standard library only."""
import argparse
import csv
import io
import json
from math import isclose, isfinite
from pathlib import Path

REF = Path(__file__).resolve().parent / "reference"


def require(condition, label):
    if not condition:
        raise ValueError(label)


def render(rows):
    text = io.StringIO()
    writer = csv.DictWriter(text, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    for row in rows:
        writer.writerow({k: format(v, ".12g") if isinstance(v, float) else v for k, v in row.items()})
    return text.getvalue().encode("utf-8")


def summarize(data, previous):
    require(data["schema"] == 1 and data["production_ready"] is False
            and data["independent_LW_validation"] == "UNRESOLVED", "unsupported validation claim")
    require(set(data["events"]) == {"536", "540"}, "event set")
    old = {(t["event"], t["year"], t["pressure_Pa"]): t["cap40"]["max_absolute_SW_fraction_error"]
           for t in previous["tests"] if t["positive"] and t["spectral"] == "sw"}
    bands, vertical = [], []
    for year, event in sorted(data["events"].items()):
        w = event["wavelength"]
        require(w["max_abs_ext550_error_per_km"] < 1e-12 and w["raw_525_over_550_column_ratio"]["n"] == 1332
                and w["active_cells_different_at_1e_12"] > 0, "spectral source cross-check")
        require([b["band"] for b in event["LW"]] == list(range(1, 17)), "missing LW bands")
        for b in event["LW"]:
            require(max(b["archive_max_abs_error"].values()) < 1e-12, "historical LW mismatch")
            require((b["requested_um"] != b["covered_um"]) == (b["band"] == 1), "unexpected clipping")
            row = dict(event=year, band=b["band"], lower_um=b["covered_um"][0],
                       upper_um=b["covered_um"][1], truncated=b["band"] == 1)
            for kind in ("tau", "absorption"):
                stats = b["area_time_mean"][kind]
                a, c = stats["archived"], stats["alternative"]
                require(a > 0 and c > 0 and isclose(100*(c/a-1), stats["change_pct"], abs_tol=1e-10),
                        "unexpected sensitivity")
                row[kind+"_from525"] = a
                row[kind+"_from550"] = c
                row[kind+"_change_pct"] = stats["change_pct"]
            require(row["tau_from525"] >= row["absorption_from525"]
                    and row["tau_from550"] >= row["absorption_from550"], "unphysical absorption")
            bands.append(row)
        for kind in ("sw", "ir"):
            require([t["surface_Pa"] for t in event[kind]] == [101325, 70000, 45000], "pressure set")
            for t in event[kind]:
                err = max(t["max_abs_moment_error"].values())
                require(err < 2e-12 and t.get("max_abs_native_SW_error", 0) < 2e-12, "column conservation")
                for period, label in enumerate(("event", "following")):
                    y = int(year)+period
                    row = dict(event=year, year=y, radiation=kind, surface_Pa=t["surface_Pa"],
                               max_abs_moment_error_24months=err)
                    for key in ("cap40_minus_split40", "mid47_minus_split40", "cap40_minus_centre70",
                                "mid47_minus_centre70", "split40_minus_split70",
                                "native_to_mid47_minus_split70", "split70_minus_centre70"):
                        if key not in t and "70" in key and kind == "ir":
                            row[key+"_max_abs_pp"] = ""
                            continue
                        x = abs(t[key][label]["peak_signed"])
                        require(isfinite(x) and x <= 1, "fraction outside domain")
                        row[key+"_max_abs_pp"] = 100*x
                    if kind == "sw":
                        baseline = old.pop((int(year), y, t["surface_Pa"]))
                        require(isclose(row["cap40_minus_centre70_max_abs_pp"], 100*baseline,
                                        abs_tol=1e-10, rel_tol=0), "B2 baseline changed")
                    vertical.append(row)
            for k, probe in event["midpoints"][kind].items():
                for span, record in probe.items():
                    actual, target = record["separate_interpolation"], record["moment_interpolation"]
                    require(isclose(actual-target, record["peak_signed"], abs_tol=1e-14), "time delta")
                    if k == "extinction":
                        require(abs(actual-target) < 1e-14, "interpolated optical depth")
                    if span == "boundary" and k in ("scattering", "scattering_g"):
                        require(isclose(actual, target*(.5 if k == "scattering" else .25),
                                        abs_tol=1e-14), "zero month boundary")
    require(len(bands) == 32 and len(vertical) == 24 and not old, "missing rows")
    return {"b3_lw_bands.csv": render(bands), "b3_vertical.csv": render(vertical)}


def check(report, output=None):
    data = json.loads(report.read_text(encoding="utf-8"))
    old = json.loads((REF / "replay.json").read_text(encoding="utf-8"))
    tables = summarize(data, old)
    if output:
        output.mkdir(exist_ok=False, parents=True)
    for name, content in tables.items():
        if output:
            with (output/name).open("xb") as dest:
                dest.write(content)
        else:
            require(content == (REF/name).read_bytes(), "review table mismatch " + name)
    print("Checked 32 LW rows, 24 vertical rows and the 12 SW comparisons with B2.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, default=REF / "b3.json")
    parser.add_argument("--output", type=Path, help="unused directory for CSV exports")
    args = parser.parse_args()
    check(args.report, args.output)
