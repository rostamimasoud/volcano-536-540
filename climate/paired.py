"""Array-level contracts for future complete monthly T63 fields. No archive reader."""
from dataclasses import dataclass, replace
import numpy as np


def check(ok, label):
    if not ok:
        raise ValueError(label)


@dataclass(frozen=True)
class Monthly:
    year: int
    iaero: int
    volcanic: bool
    yyyymm: tuple
    days: tuple
    lat: np.ndarray
    lon: np.ndarray
    variable: str
    units: str
    statistic: str
    field: np.ndarray
    pressure_hpa: int | None = None


def validate(v):
    check(v.year in (536, 540), "unexpected event")
    check(tuple(v.yyyymm) == tuple(100*v.year + m for m in range(1, 13)), "calendar axis")
    check(tuple(v.days) in [(31, feb, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
                            for feb in (28, 29)], "supply actual calendar month lengths")
    check(v.statistic == "monthly_mean", "snapshots are not monthly means")
    coords = np.degrees(np.arcsin(np.polynomial.legendre.leggauss(96)[0]))
    check(v.lat.shape == (96,) and np.allclose(v.lat, coords[::-1] if v.lat[0] > 0 else coords,
                                                atol=1e-5, rtol=0), "expected Gaussian latitudes")
    check(v.lon.shape == (192,) and np.allclose(v.lon, np.arange(192)*1.875, atol=1e-6, rtol=0),
          "expected east longitudes starting at zero")
    allowed = {"tas": "K", "ta": "K", "toa_sw_net_down": "W m-2",
               "toa_lw_net_down": "W m-2", "toa_net_down": "W m-2"}
    check(v.variable in allowed and v.units == allowed[v.variable], "variable, direction or units")
    if v.variable == "ta":
        check(v.pressure_hpa in (850, 500, 200, 100, 50, 10), "unsupported pressure")
    else:
        check(v.pressure_hpa is None, "unexpected pressure label")
    x = np.ma.asarray(v.field, dtype=float)
    check(x.shape == (12, 96, 192) and np.isfinite(x.compressed()).all(), "invalid monthly field")
    mask = np.ma.getmaskarray(x)
    check(not mask.any() or v.variable == "ta", "missing surface or TOA cells")
    check(not mask.all(axis=(1, 2)).any(), "entire month missing")
    return x


def net_toa(sw, lw):
    """The caller must establish the sign convention from the original flux metadata."""
    a, b = validate(sw), validate(lw)
    check(sw.variable == "toa_sw_net_down" and lw.variable == "toa_lw_net_down",
          "expected net shortwave and net longwave, positive down")
    for attr in ("year", "iaero", "volcanic", "yyyymm", "days", "lat", "lon"):
        check(np.array_equal(getattr(sw, attr), getattr(lw, attr)), "flux pair " + attr)
    return replace(sw, variable="toa_net_down", field=a + b)


def double_difference(event536, control536, event540, control540):
    """Require four aligned series. Pair in each calendar year before comparing events."""
    all_runs = (event536, control536, event540, control540)
    arrays = []
    for v, y, role in zip(all_runs, (536, 536, 540, 540), (8, 9, 8, 9)):
        check(v.year == y and v.iaero == role and v.volcanic == (role == 8), "wrong pairing")
        x = validate(v)
        check(v.variable == event536.variable and v.pressure_hpa == event536.pressure_hpa,
              "incompatible fields")
        check(np.array_equal(v.lat, event536.lat) and np.array_equal(v.lon, event536.lon),
              "unaligned grids")
        check(tuple(v.days) == tuple(event536.days), "unaligned month lengths")
        check(np.array_equal(np.ma.getmaskarray(x), np.ma.getmaskarray(event536.field)),
              "use an explicit common validity mask")
        arrays.append(x)
    d536, d540 = arrays[0] - arrays[1], arrays[2] - arrays[3]
    return d536, d540, d540 - d536


def domain_mean(delta, template, season, region=None):
    """Return a duration-weighted mean of monthly area means and each valid area fraction."""
    validate(template)
    check(season in ("annual", "JJA"), "unknown season")
    x = np.ma.asarray(delta, dtype=float)
    check(x.shape == template.field.shape and np.isfinite(x.compressed()).all()
          and np.array_equal(np.ma.getmaskarray(x), np.ma.getmaskarray(template.field)),
          "unmatched field support")
    select = np.ones((96, 192), dtype=bool) if region is None else np.asarray(region)
    check(select.shape == (96,192) and select.dtype == bool and select.any(), "region mask")
    w = np.polynomial.legendre.leggauss(96)[1][:, None] * select
    months = np.arange(12) if season == "annual" else np.arange(5,8)
    valid = ~np.ma.getmaskarray(x)[months]
    area = (valid*w).sum(axis=(1,2))
    check((area > 0).all(), "empty monthly support")
    means = (x[months].filled(0.) * w).sum(axis=(1,2)) / area
    return float(np.average(means, weights=np.asarray(template.days)[months])), area / w.sum()
