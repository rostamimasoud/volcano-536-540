"""Paired TOA budgets. The archived fields below are a failed-placement regression case."""
import csv
import hashlib
from pathlib import Path
import numpy as np
from vertical import require

HASHES = {
    "536": "4eae0c36d03cfa3489615419443e11b909c105f42c17141e6f70b979e44ebf8a",
    "540": "5fe1501c4227da24081218493346340dd8f5e34f06f8cfbad7c8c6fdacdf319c",
    "monthly_responses.csv": "7fa45305244d828a13fec04c9175cf7ea4026463253a0aab25d49254100e20ff",
    "annual_jja_responses.csv": "d8f90f3002336c1171dbf9bc7ac560bbe0066eee1c41ac9519646cf2d54e362b",
}
DAYS = np.array([31,29,31,30,31,30,31,31,30,31,30,31])
WINDOWS = {**{f"M{k+1:02d}": [k] for k in range(12)}, "JJA": [5,6,7], "ANNUAL": list(range(12))}
LAT, WEIGHT = np.polynomial.legendre.leggauss(96)
LAT = np.rad2deg(np.arcsin(LAT[::-1]))
WEIGHT = WEIGHT[::-1]/2
REGIONS = {"GLOBAL": np.ones(96, bool), "NHET": LAT >= 30,
           "TROP": abs(LAT) < 30, "SHET": LAT <= -30}


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def mean(zonal, region="GLOBAL", window="ANNUAL"):
    require(zonal.shape == (96, 12) and np.isfinite(zonal).all(), "expected 96 x 12")
    ix = REGIONS[region]
    m = WINDOWS[window]
    monthly = np.average(zonal[ix], axis=0, weights=WEIGHT[ix])
    return float(np.average(monthly[m], weights=DAYS[m]))


def fields(path, year):
    require(sha(path) == HASHES[year], "archived delta field fingerprint")
    suffix = "_delta_Wm2" if year == "536" else ""
    with np.load(path, allow_pickle=False) as z:
        np.testing.assert_allclose(z["lat"], LAT, atol=1.e-9, rtol=0)
        np.testing.assert_array_equal(z["lon"], np.arange(192)*1.875)
        out = {}
        for key, name in zip(("SW", "LW", "NET"), ("srad0", "trad0", "net_toa")):
            x = z[name+"_monthly"+suffix]
            require(x.shape == (12, 96, 192) and np.isfinite(x).all(), "grid")
            np.testing.assert_allclose(np.average(x, weights=DAYS, axis=0),
                                       z[name+"_annual"+suffix], atol=1.e-10, rtol=0)
            out[key] = x
        np.testing.assert_allclose(out["NET"], out["SW"]+out["LW"], atol=1.e-10, rtol=0)
    return {key: x.mean(axis=2).T for key, x in out.items()}


def history(path536, path540, tables):
    x, y = fields(path536, "536"), fields(path540, "540")
    reference = {}
    for name in ("monthly_responses.csv", "annual_jja_responses.csv"):
        path = tables/name
        require(sha(path) == HASHES[name], "historical table changed")
        with path.open(encoding="utf-8-sig", newline="") as f:
            for row in csv.DictReader(f):
                if row["region"] == "GLOBAL" and row["variable"] in x:
                    reference[row["period"], row["variable"]] = [
                        float(row[k]) for k in ("delta_536","delta_540","delta_delta_540_minus_536")]
    rows = []
    for period in WINDOWS:
        for var in x:
            a, b = x[var], y[var]
            g = [mean(v, window=period) for v in (a, b, b-a)]
            np.testing.assert_allclose(g, reference.pop((period, var)), atol=1.e-10, rtol=0)
            parts = [mean(b-a, reg, period)*WEIGHT[REGIONS[reg]].sum()
                     for reg in ("NHET", "TROP", "SHET")]
            require(abs(sum(parts)-g[2]) < 1.e-10 and abs(g[1]-g[0]-g[2]) < 1.e-10, "budget")
            rows.append(dict(status="ARCHIVED_PLACEMENT_FAILED", period=period, net_down=var,
                             d536_Wm2=g[0], d540_Wm2=g[1], dd_Wm2=g[2],
                             NHET_contrib=parts[0], tropics_contrib=parts[1], SHET_contrib=parts[2]))
    require(not reference, "unmatched historical budgets")
    return rows
