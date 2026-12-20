"""B3 offline optical checks. No radiative-transfer solver or forcing writer."""
import json
from pathlib import Path

import numpy as np

from vertical import require

# The range of band 1 extends beyond the LUT. The replay clips its wavelength interval.
LW_EDGES_CM = np.array([10, 350, 500, 630, 700, 820, 980, 1080, 1180, 1390, 1480,
                        1800, 2080, 2250, 2380, 2600, 3250], dtype=float)
CUT_PA = 25000.


def reference_pa(alt_km):
    """Use the converter's reference atmosphere only within the source support."""
    h = 1000. * np.asarray(alt_km, dtype=float)
    require(np.all((h >= 0) & (h <= 47000)), "outside reference atmosphere")
    g = 9.80665 * .0289644 / 8.3144598
    out = np.empty_like(h)
    for bottom, top, p, temp, lapse in [(0, 11000, 101325., 288.15, -.0065),
            (11000, 20000, 22632.1, 216.65, 0.), (20000, 32000, 5474.89, 216.65, .001),
            (32000, 47001, 868.02, 228.65, .0028)]:
        mask = (h >= bottom) & (h < top)
        dz = h[mask] - bottom
        out[mask] = (p * np.exp(-g * dz / temp) if lapse == 0.
                     else p * (temp / (temp + lapse * dz)) ** (g / lapse))
    return out


def l47_edges(ps):
    coefs = json.loads((Path(__file__).parent / "reference/l47.json").read_text())
    edges = np.array(coefs["hyai"]) + ps * np.array(coefs["hybi"])
    require(edges[0] == 0 and edges[-1] == ps and np.all(np.diff(edges) > 0), "bad L47 interfaces")
    return edges


def overlap(src, dst, cut=None):
    """Map integrated quantities by fraction of source log-pressure interval.

    src and dst increase downward. Zero is allowed only at the model top.
    A cut restricts the overlap before summation to pressure <= cut.
    Do not silently redistribute truncated material.
    """
    src, dst = np.asarray(src, float), np.asarray(dst, float)
    for x in (src, dst):
        require(x.ndim == 1 and x.size >= 2 and np.all(np.isfinite(x))
                and np.all(np.diff(x) > 0), "strictly ascending interfaces required")
    require(src[0] > 0 and dst[0] >= 0, "bad top boundary")
    left = np.maximum(src[:-1], dst[:-1, None])
    right = np.minimum(src[1:], dst[1:, None])
    if cut is not None:
        require(np.isfinite(cut) and cut > 0, "bad pressure threshold")
        right = np.minimum(right, cut)
    weights = np.log(np.maximum(right, left) / left) / np.log(src[1:] / src[:-1])
    require(np.max(weights.sum(axis=0)) <= 1. + 1.e-12, "overlapping targets")
    return weights


def transfer(matrix, values):
    """Sum only positive overlaps, avoiding platform-specific dense BLAS accumulation."""
    require(matrix.shape[1] == values.shape[0], "layer mismatch")
    out = np.zeros((matrix.shape[0], *values.shape[1:]), dtype=float)
    for dst, src in zip(*np.nonzero(matrix)):
        out[dst] += matrix[dst, src] * values[src]
    return out


def moments(tau, omega, g=None):
    """Transport extensive quantities instead of averaging albedo and asymmetry directly."""
    require(tau.shape == omega.shape and np.isfinite(tau).all() and np.all(tau >= 0)
            and np.all((omega >= 0) & (omega <= 1)), "bad optical state")
    scatter = tau * omega
    values = {"extinction": tau, "scattering": scatter, "absorption": tau * (1 - omega)}
    if g is not None:
        require(g.shape == tau.shape and np.all(np.abs(g) <= 1), "bad asymmetry")
        values["scattering_g"] = scatter * g
    return values


def check_moments(matrix, values):
    errors = {}
    out = {}
    for k, v in values.items():
        out[k] = transfer(matrix, v)
        errors[k] = float(np.max(abs(v.sum(axis=0) - out[k].sum(axis=0))))
    require(max(errors.values()) < 2.e-12, "loss outside model support or nonconservative transfer")
    require(np.allclose(out["extinction"], out["scattering"] + out["absorption"],
                        atol=1.e-14, rtol=1.e-12), "inconsistent optical moments")
    if "scattering_g" in out:
        require(np.all(abs(out["scattering_g"]) <= out["scattering"] + 1.e-14), "phase moment")
    return errors, out["extinction"]


def time_probe(values, weight):
    """Compare means of moments with moments of means at archived slot boundaries.

    Input order is tau, omega, optionally g. The last axis contains consecutive slots.
    These are bin contributions before vertical sampling and reader normalization.
    """
    require(0 <= weight <= 1 and len(values) in (2, 3) and values[0].shape[-1] >= 2,
            "invalid time interpolation")

    def mix(x):
        return (1-weight)*x[..., :-1] + weight*x[..., 1:]

    desired = {key: mix(x) for key, x in moments(*values).items()}
    separate = moments(*(mix(x) for x in values))
    return desired, separate


def event_mean(a):
    """T63 Gaussian area and 366-day weighted mean of 12 supplied zonal fields."""
    require(a.shape == (96, 12) and np.isfinite(a).all(), "zonal event-year fields")
    weights = np.polynomial.legendre.leggauss(96)[1][::-1]
    duration = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    return float(np.average(np.average(a, axis=0, weights=weights), weights=duration))


def lut_at(wl, radius, values, wavelength, local_radius):
    """Bilinear interpolation on the archived wavelength and effective-radius grid."""
    require(wl[0] <= wavelength <= wl[-1] and np.all((local_radius >= radius[0]) &
            (local_radius <= radius[-1])), "requested optics outside LUT")
    i = np.searchsorted(wl, wavelength, side="right").clip(1, len(wl)-1)
    w = (wavelength - wl[i-1]) / (wl[i] - wl[i-1])
    return np.interp(local_radius, radius, (1-w)*values[i-1] + w*values[i])


def band_average(wl, radius, values, left, right):
    """Archived nine-point, equally spaced wavelength trapezoid, clipped to LUT support."""
    low, high = max(left, wl[0]), min(right, wl[-1])
    require(high > low, "empty band")
    at_nodes = [lut_at(wl, radius, values, x, radius) for x in np.linspace(low, high, 9)]
    return np.average(at_nodes, axis=0, weights=[1, 2, 2, 2, 2, 2, 2, 2, 1])


def lw_spectral_tables(lut):
    wl, radius, ratio, albedo = (lut[k] for k in ("wl", "reff", "extrat", "ssa"))
    require(np.all(np.diff(wl) > 0) and np.all(np.diff(radius) > 0), "unordered LUT")
    ref = np.flatnonzero(np.abs(wl-.55) < 1.e-6)
    require(len(ref) == 1 and np.all(ratio[ref[0]] == 1.), "LUT normalization mismatch")
    limits = 1.e4 / LW_EDGES_CM
    return [(band_average(wl, radius, ratio, lo, hi),
             band_average(wl, radius, albedo, lo, hi)) for hi, lo in zip(limits, limits[1:])]


def bin_source(z, edges, lat_map):
    """Recreate the old radius convention once. Change only the wavelength for sensitivity."""
    p = reference_pa(z["alt"])
    require(np.all(np.diff(edges) < 0) and np.allclose([edges[0], edges[-1]], p[[0, -1]],
                                                       atol=1e-8, rtol=0), "source support")
    bins = np.clip(np.searchsorted(-edges, -p) - 1, 0, 39)
    radius = z["reff"]
    extinction = z["ext"]
    binned = np.zeros((3, 40, len(lat_map), radius.shape[0]))
    require(np.array_equal(z["wl"][2:4], [.525, .55]), "unexpected wavelength grid")
    for k in range(40):
        ix = np.flatnonzero(bins == k)
        require(len(ix) > 0, "unexpected empty altitude bin")
        binned[0, k] = radius[:, :, ix].mean(axis=2)[:, lat_map].T
        for n in (1, 2):
            binned[n, k] = (.5*extinction[:, :, ix, n+1].sum(axis=2))[:, lat_map].T
    return binned
