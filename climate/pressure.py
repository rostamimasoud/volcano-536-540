"""T63 pressure-level tools. Caller supplies authenticated physical grids, never spectra."""
from dataclasses import dataclass, replace
from pathlib import Path
import sys

import numpy as np

if __package__:
    from .paired import Monthly, check, domain_mean, double_difference, validate
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from paired import Monthly, check, domain_mean, double_difference, validate


LEVELS = (850, 500, 200, 100, 50, 10)
GRID = (96, 192)
APPROX = "interpolate_monthly_means"
DIRECT = "monthly_mean_on_pressure_levels"


def _data(x, shape, label, masked=False):
    check(not np.iscomplexobj(x), label + " cannot contain complex coefficients")
    a = np.ma.asarray(x, dtype=float)
    check(a.shape == shape, label + " shape")
    check(masked or not np.ma.is_masked(a), label + " missing values")
    vals = a.compressed() if np.ma.is_masked(a) else a.data
    check(np.all(np.isfinite(vals)), label + " nonfinite values")
    return a


def remap(temperature_k, ps_pa, hyam_pa, hybm):
    """One physical grid at a time, top to bottom. Never extrapolate or bridge gaps."""
    t = _data(temperature_k, (47, *GRID), "L47 temperature", True)
    vals = t.compressed()
    check(np.all((vals > 0) & (vals < 1000)), "check K and fill values")
    ps = _data(ps_pa, GRID, "surface pressure").data
    check(np.all((ps >= 20000) & (ps <= 120000)), "check surface pressure in Pa")
    a = _data(hyam_pa, (47,), "full-level A").data
    b = _data(hybm, (47,), "full-level B").data
    p = a[:, None, None] + b[:, None, None] * ps
    check(np.isfinite(p).all() and (p[0] > 0).all() and (np.diff(p, axis=0) > 0).all()
          and (p[-1] <= ps).all(), "invalid full-level pressure or order")
    jj, ii = np.indices(GRID)
    valid = ~np.ma.getmaskarray(t)
    clean = t.filled(0.)
    result = np.ma.masked_all((len(LEVELS), *GRID), dtype=float)
    for k, hpa in enumerate(LEVELS):
        target = hpa * 100
        hi = np.sum(p < target, axis=0).clip(1, 46)
        top = (hi - 1, jj, ii)
        bot = (hi, jj, ii)
        p0, p1 = p[top], p[bot]
        supported = (target >= p0) & (target <= p1) & (target <= ps)
        supported &= (valid[top] | (target == p1)) & (valid[bot] | (target == p0))
        w = np.log(target / p0) / np.log(p1 / p0)
        result[k] = np.ma.array((1. - w) * clean[top] + w * clean[bot], mask=~supported)
    return result


@dataclass(frozen=True)
class Month:
    """Aligned monthly means. On native levels include all three pressure inputs."""
    yyyymm: int
    days: int
    temperature_k: np.ndarray
    ps_pa: np.ndarray | None = None
    hyam_pa: np.ndarray | None = None
    hybm: np.ndarray | None = None


@dataclass(frozen=True)
class Profile:
    method: str
    levels: tuple


def assemble(frames, *, year, iaero, volcanic, lat, lon, statistic, units, method, levels):
    """Stream twelve monthly records of one run. The method must be explicit."""
    check(statistic == "monthly_mean" and units == "K", "require monthly means in K")
    check(method in (DIRECT, APPROX), "unknown method")
    check(tuple(levels) == (LEVELS if method == DIRECT else tuple(range(1, 48))),
          "pressure levels in hPa or top-first model levels 1..47")
    check(year in (536, 540) and iaero in (8, 9) and volcanic == (iaero == 8), "experiment")
    history = np.ma.masked_all((len(LEVELS), 12, *GRID), dtype=float)
    dates, days = [], []
    for i, frame in enumerate(frames):
        check(i < 12 and frame.yyyymm == year * 100 + i + 1, "month sequence")
        aux = (frame.ps_pa, frame.hyam_pa, frame.hybm)
        if method == DIRECT:
            check(all(x is None for x in aux), "do not apply pressure conversion twice")
            x = _data(frame.temperature_k, (len(LEVELS), *GRID), "pressure-level K", True)
            vals = x.compressed()
            check(((vals > 0) & (vals < 1000)).all(), "check K and fill values")
        else:
            check(all(x is not None for x in aux), "missing surface pressure or coefficients")
            x = remap(frame.temperature_k, *aux)
        history[:, i] = x
        dates.append(frame.yyyymm)
        days.append(frame.days)
    check(len(days) == 12, "incomplete calendar")
    layers = tuple(Monthly(year, iaero, volcanic, tuple(dates), tuple(days), np.asarray(lat),
                           np.asarray(lon), "ta", units, statistic, history[j], p)
                   for j, p in enumerate(LEVELS))
    for layer in layers:
        validate(layer)
    return Profile(method, layers)


def compare(profiles, hpa, season, region=None):
    """Report common-support regional means, full-grid maps and zonal means for one level."""
    check(season in ("annual", "JJA") and hpa in LEVELS, "unsupported season or pressure")
    check(len(profiles) == 4 and profiles[0].method in (DIRECT, APPROX)
          and all(v.method == profiles[0].method for v in profiles), "four like methods required")
    series = [v.levels[LEVELS.index(hpa)] for v in profiles]
    check(all(v.variable == "ta" and v.pressure_hpa == hpa for v in series), "wrong level")
    raw = [validate(v) for v in series]
    mask = np.logical_or.reduce([np.ma.getmaskarray(x) for x in raw])
    common = [replace(v, field=np.ma.array(x, mask=mask)) for v, x in zip(series, raw)]
    contrasts = double_difference(*common)
    ix = np.arange(12) if season == "annual" else np.arange(5, 8)
    weight = np.asarray(common[0].days)[ix]
    out = dict(method=profiles[0].method, pressure_hpa=hpa, season=season,
               units="K", months=ix + 1, lat=series[0].lat, lon=series[0].lon,
               longitude_fraction_by_month=(~mask[ix]).mean(axis=2))
    for name, delta in zip(("delta536", "delta540", "delta_delta"), contrasts):
        mean, fraction = domain_mean(delta, common[0], season, region)
        # Maps keep cells present all season. Zonal means use the common cells in
        # each month, with a masked result where an entire latitude is missing.
        x = delta[ix]
        zonal = x.mean(axis=2)
        out[name] = dict(
            region_mean=mean,
            map=np.ma.array(np.average(x.filled(0.), weights=weight, axis=0),
                            mask=mask[ix].any(axis=0)),
            zonal=np.ma.array(np.average(zonal.filled(0.), weights=weight, axis=0),
                              mask=np.ma.getmaskarray(zonal).any(axis=0)))
        out["region_fraction_by_month"] = fraction
    return out
