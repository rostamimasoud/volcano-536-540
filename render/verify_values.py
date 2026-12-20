"""Cross-check the selected panels using saved tables only. Python standard library."""
from pathlib import Path
import csv
import hashlib
import math
import statistics
from collections import Counter

ROOT = Path(__file__).resolve().parents[1]


def need(value, message):
    if not value:
        raise ValueError(message)


def read(path):
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load(root):
    source = {}
    for name in ("datasets", "climate_assets"):
        for r in read(root / "catalog" / (name + ".csv")):
            source[r["id"]] = r

    def rows(key):
        r = source[key]
        p = (root / r["repository_file"]).resolve(strict=True)
        need(p.is_relative_to(root), "Path " + key)
        need(hashlib.sha256(p.read_bytes()).hexdigest() == r["sha256"], "Digest " + key)
        return read(p)
    return rows


def near(a, b, label, tol=1e-10):
    need(math.isclose(float(a), float(b), rel_tol=0, abs_tol=tol), label)


def unique(rows, *fields):
    pairs = {tuple(r[n] for n in fields): r for r in rows}
    need(len(rows) == len(pairs), "Repeated key " + str(fields))
    return pairs


def source_check(rows):
    sites = rows("T01")
    counts = Counter((r["Event"], r["Hemisphere"]) for r in sites if r["Quantitative_Member"] == "YES")
    need(counts == {("536", "Greenland"): 4, ("536", "Antarctica"): 1,
                    ("540", "Greenland"): 4, ("540", "Antarctica"): 4}, "Event coverage")
    wais, = [r for r in sites if r["Event"] == "536" and r["Hemisphere"] == "Antarctica"]
    need(wais["Core"] == "WAIS", "Antarctic identity")
    near(wais["Value"], 8.3, "WAIS observation")
    near(wais["Uncertainty"], 3.5, "WAIS uncertainty")
    q = rows("P19")
    for site, value in (("Tunu2013", .59), ("NEEM-2011-S1", .50)):
        r, = [r for r in q if site in r["Quantity"]]
        need(r["Event"] == "536", site)
        near(r["Value"], value, site)
        near(r["Uncertainty"], .08, site)
    hs, = [r for r in q if r["Event"] == "540"]
    need("qualitative" in hs["Evidence_Type"].lower() and not hs["Uncertainty"], "540 isotope class")
    win = [r for r in rows("P40") if r["Chronology_Scale"] == "revised" and r["Region"] != "Overlap"]
    need(len(win) == 2 and max(float(r["Start_CE"]) for r in win) == 537.66
         and min(float(r["End_CE"]) for r in win) == 538.5, "Chronology overlap")
    need([r["Core_Count"].split()[0] for r in rows("P41")] == ["4", "1", "13", "4", "14"],
         "Event and calendar record types")
    p = unique(rows("T03"), "branch")
    for r in rows("P02"):
        if r["role"] == "catalog":
            continue
        branch = ("536_RAW_" if r["event"] == "536" else "540_") + r["label"].split()[-1]
        for dest, src in (("median_TgS", "median"), ("q16", "q16"), ("q84", "q84"),
                          ("q02_5", "q02_5"), ("q97_5", "q97_5")):
            near(r[dest], p[branch,]["VSSI_corrected_" + src], branch)
    for branch, target in (("536_RAW_TF2", 22.500), ("540_TF1", 34.788), ("536_RAW_TF1", 36.933)):
        near(p[branch,]["VSSI_corrected_median"], target, branch)
    print("Sites, deposition, chronology and prior | sites, isotope attribution, time windows and corrected branches")


def optical_check(rows):
    draws = unique(rows("T05"), "event", "draw_index")
    data = unique(rows("P08"), "scenario_id", "draw_index")
    original = unique(rows("T08"), "scenario_id", "draw_index")
    scenarios = rows("T07")
    need(len(data) == 2500 and set(data) == set(original) and len(draws) == 500, "Draw keys")
    need(len(scenarios) == 10, "Scenario count")
    for sc in scenarios:
        key = sc["scenario_id"]
        near(sc["height_km"], {"30": 23.8486, "100": 16.1797, "150": 13.6084}[sc["pressure_hPa"]], key)
        weights = []
        for index in range(250):
            at = key, str(index)
            d = data[at]
            w = draws[sc["event"], str(index)]
            near(d["VSSI_TgS"], w["VSSI_TgS"], "Sulfur mass")
            near(d["VSSI_TgS"], original[at]["VSSI_TgS"], "Archive mass")
            near(d["weight_corrected"], w["weight_corrected"], "Corrected weights")
            weights.append(float(d["weight_corrected"]))
            for domain in ("GLOBAL", "NHET", "SHET"):
                integral = float(d["I_" + domain])
                near(integral, original[at]["I_" + domain + "_AODmonth"], "Optical integral")
                if domain != "SHET":
                    near(integral / float(d["VSSI_TgS"]), d["eta_" + domain], "Same-draw denominator")
            north, south = (float(d["I_" + h]) for h in ("NHET", "SHET"))
            near((north - south) / (north + south), d["A_H"], "Extratropical contrast")
        near(sum(weights), 1, key, 1e-8)
        need(min(weights) > 0, key)
    for event, mass in (("536", 22.952164), ("540", 34.762802)):
        near(draws[event, "125"]["VSSI_TgS"], mass, event, 1e-6)
    summaries = unique([r for r in rows("T10") if r["draw_weights"] == "corrected"], "scenario_id", "metric")
    for table in ("P07", "P16", "P32"):
        for r in rows(table):
            v = summaries[r["scenario_id"], r["metric"]]
            need(r["draw_weights"] == "corrected", "Weights " + table)
            for f in ("q05", "q16", "median", "q84", "q95"):
                near(r[f], v[f], table + " " + f)
    ratios = unique([r for r in rows("T11") if r["draw_weights"] == "corrected"], "scenario_536", "metric")
    for (a, stat), r in ratios.items():
        b = r["reference_540"]
        need(b == "540_C15_H30_" + a.split("_")[-1], "Same-month reference")
        value = float(summaries[a, stat]["median"]) / float(summaries[b, stat]["median"])
        near(value, r["ratio_of_medians"], "Ratio of rounded medians", 7e-5)
    for suffix, metric, target in [("30_JAN", "eta_NHET", 2.1725), ("30_JAN", "eta_GLOBAL", .8987),
                                   ("30_JAN", "I_NHET_AODmonth", 1.4062),
                                   ("100_JAN", "I_NHET_AODmonth", .9449), ("100_JUL", "I_NHET_AODmonth", 1.0228)]:
        near(ratios["536_C56_H" + suffix, metric]["ratio_of_medians"], target, suffix + metric)
    for tag in ("P13", "P14", "P33", "P34"):
        field = rows(tag)
        need([float(r["altitude_km"]) for r in field] == [5+.5*i for i in range(70)], tag)
        need(all(len(r) == 37 for r in field), "36 latitude cells")
        if tag in ("P13", "P14"):
            count = sum(float(v) != 0 for r in field if float(r["altitude_km"]) > 35
                        for k, v in r.items() if k.startswith("lat"))
            need(count == 324, "Upper grid coverage")
        else:
            need(sum(v == "" for r in field for v in r.values()) == 458, "Missing radius cells")
    for k in (26, 29):
        mid, low, high = (rows("P" + str(i)) for i in range(k, k + 3))
        need(len(mid) == len(low) == len(high) == 36, "SAOD latitude cells")
        for m, lo, hi in zip(mid, low, high):
            need(list(m) == list(lo) == list(hi) and len(m) == 38, "SAOD node alignment")
            for a, b, c in zip(lo.values(), m.values(), hi.values()):
                need(float(a) <= float(b) <= float(c), "SAOD percentile order")
    print("Optics, efficiency, pressure, uncertainty and particle size | 2500 draw records, 70 heights, masks, quantiles and ratios")


def longwave_check(rows):
    prof = rows("C14")
    need(len(prof) == 48, "Interface count")
    for r in prof:
        near(r["low_536_pct"], r["low_540_pct"], "Shared low placement")
    for r in rows("C15"):
        change = (float(r["V2_reference_abs"]) / float(r["V1_reference_abs"]) - 1) * 100
        near(r["V2_minus_V1_pct"], change, "Difference relative to V1")
    val = unique([r for r in rows("C16") if r["period"] == "ANNUAL"], "region", "thermal", "event")
    for region, targets in (("GLOBAL", ((5.22, 10.08), (6.76, 12.13))), ("NHET", ((16.41, 7.79), (20.32, 9.61)))):
        for table, pair in zip(("V1", "V2"), targets):
            a, b = (val[region, table, event] for event in ("536", "540"))
            for row, expected in zip((a, b), pair):
                near(row["native_Wm2"], expected, "Native flux", .005)
                need(float(row["native_Wm2"]) > float(row["low_Wm2"]), "Placement comparison")
            for field in ("native_Wm2", "low_Wm2"):
                need((float(a[field]) - float(b[field])) * (1 if region == "NHET" else -1) > 0,
                     "Regional contrast")
    print("Longwave | paired column test, thermal bands and annual flux labels")


def context_check(rows):
    records = rows("P37")
    for q in rows("P38"):
        members = [r for r in records if r["region"] == q["region"]]
        need(len(members) == len({r["member"] for r in members}) == int(q["n_members"]) == 10, "Pairs")
        diff = [float(r["anomaly_540_degC"]) - float(r["anomaly_536_degC"]) for r in members]
        for v, r in zip(diff, members):
            near(v, r["paired_anomaly_540_minus_536_degC"], "Year order")
        near(statistics.median(diff), q["paired_540_minus_536_median_degC"], "Paired median")
        need(sum(v > 0 for v in diff) == int(q["count_positive"]) == 9, "Pair count")
    proxy = unique(rows("P39"), "site", "year")
    for site, vals in (("Alps", (-1.169779331, -1.601407114)), ("Altai", (-4.377902644, -3.738487871))):
        for year, value in zip(("536", "540"), vals):
            near(proxy[site, year]["anomaly_degC"], value, "Proxy record")
    print("Summer context | within-member differences and site records")


def main(root=ROOT):
    rows = load(root)
    for check in (source_check, optical_check, longwave_check, context_check):
        check(rows)


if __name__ == "__main__":
    main()
