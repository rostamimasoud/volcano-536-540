"""Band moments and an isolated, non-scattering longwave transfer experiment."""
import numpy as np
from optics import LW_EDGES_CM, reference_pa
from vertical import require

# Wavenumbers in inverse cm. Restrict band 1 to shared measured table support.
LIMITS = LW_EDGES_CM.copy()
LIMITS[0] = 100.
H, C, K = 6.62607015e-34, 299792458., 1.380649e-23


def spectral_exitance(wn, temperature):
    """Blackbody hemispheric exitance W m-2 (cm-1)-1."""
    n = 100. * np.asarray(wn, float)
    require(np.all(n > 0.) and np.all(np.asarray(temperature) > 0.), "nonpositive radiance input")
    return 100. * 2 * np.pi * H * C**2 * n**3 / np.expm1(H*C*n/(K*temperature))


def nodes(a, b, knots=(), order=8):
    x, w = np.polynomial.legendre.leggauss(order)
    mid = np.asarray(knots, float)
    edges = np.unique(np.r_[a, mid[(mid > a) & (mid < b)], b])
    half = np.diff(edges)[:, None] / 2
    return (edges[:-1, None] + half*(1+x)).ravel(), (half*w).ravel()


def thermal_spectrum(temperature):
    """Integrated exitance for the 16 retained intervals, temperature in kelvin."""
    out = []
    for a, b in zip(LIMITS, LIMITS[1:]):
        wn, w = nodes(a, b, order=24)
        out.append((spectral_exitance(wn, np.asarray(temperature)[..., None])*w).sum(axis=-1))
    return np.stack(out, axis=0)


def clean_table(dataset, version):
    require(version in ("V1", "V2"), "unrecognized table")
    def array(k):
        x = dataset[k][:]
        require(not np.ma.is_masked(x) and np.isfinite(x).all(), "incomplete table")
        return np.asarray(x, float)
    w, r, ratio, albedo = map(array, ("wl", "reff", "extrat", "ssa"))
    require(ratio.shape == albedo.shape == (w.size, r.size), "LUT axis order")
    require(np.all(np.diff(w) > 0) and np.all(np.diff(r) > 0)
            and w[0] < .525 and w[-1] >= 100., "unexpected LUT domain")
    keep = np.ones(r.shape, bool)
    if version == "V2":
        keep = (array("ecs") > 0) & (array("vol_unit") > 0) & (array("sad_unit") > 0)
    r, ratio, albedo = r[keep], ratio[:, keep], albedo[:, keep]
    audit = dict(wavelengths=len(w), raw_radii=len(keep), kept_radii=len(r),
                 negative_extinction=int(np.sum(ratio < 0)),
                 clipped_albedo=int(np.sum((albedo < 0) | (albedo > 1))),
                 grid_um=[float(w[0]), float(w[-1])])
    if version == "V1":
        require(not audit["negative_extinction"] and not audit["clipped_albedo"], "unexpected V1")
    return (w, r, ratio.clip(0.), albedo.clip(0., 1.)), audit


def wavelength(w, data, query):
    """Piecewise-linear wavelength interpolation on all effective radius nodes."""
    x = np.atleast_1d(query)
    require(x.min() >= w[0] and x.max() <= w[-1], "spectral extrapolation")
    i = np.clip(np.searchsorted(w, x), 1, len(w)-1)
    u = ((x-w[i-1]) / (w[i]-w[i-1]))[:, None]
    return (1-u)*data[i-1] + u*data[i]


def band_fields(table, radius, tau525, temperature=250., order=8):
    """Native cell extinction and absorption. The 525 nm divisor is local to each cell."""
    w, r, ratio, albedo = table
    require(radius.shape == tau525.shape and np.isfinite(tau525).all() and np.all(tau525 >= 0)
            and np.all((radius >= r[0]) & (radius <= r[-1])), "unsupported radius or tau")
    i = np.clip(np.searchsorted(r, radius), 1, len(r)-1)
    u = (radius-r[i-1]) / (r[i]-r[i-1])
    divisor = np.interp(radius, r, wavelength(w, ratio, .525)[0])
    require(np.all(divisor > 0), "nonpositive 525 nm reference")
    factor = tau525/divisor
    tau, absorption = [], []
    for left, right in zip(LIMITS, LIMITS[1:]):
        wn, q = nodes(left, right, 1e4/w, order)
        weight = q*spectral_exitance(wn, temperature)
        weight = (weight/weight.sum())[:, None]
        e = wavelength(w, ratio, 1e4/wn)
        a = 1 - wavelength(w, albedo, 1e4/wn)
        # Integrate the product of two linearly interpolated functions of radius.
        # The cross term is necessary. Multiplying two band averages is not equivalent.
        ext = np.sum(weight*e, axis=0)
        ab = np.sum(weight*e*a, axis=0)
        cross = np.sum(weight*(e[:, :-1]*a[:, 1:] + e[:, 1:]*a[:, :-1]), axis=0)
        tau.append(factor*((1-u)*ext[i-1] + u*ext[i]))
        absorption.append(factor*((1-u)**2*ab[i-1] + u*u*ab[i] + u*(1-u)*cross[i-1]))
    tau, absorption = map(np.stack, (tau, absorption))
    require(np.isfinite(tau).all() and np.all((absorption >= 0) & (absorption <= tau + 1e-14)),
            "invalid absorption")
    return tau, absorption


def standard_profile(p):
    """Use the same reference atmosphere as the height-to-pressure convention."""
    z = np.arange(0., 47.001, .01)
    p_ref = reference_pa(z)
    # Only layers with aerosol matter. Hold 47 km temperature above this support.
    height = np.interp(np.log(p), np.log(p_ref[::-1]), z[::-1])
    return np.interp(height, [0., 11., 20., 32., 47.], [288.15, 216.65, 216.65, 228.65, 270.65])


def lw_response(tau_abs, profile_k, surface_k=288.15, order=16):
    """Decrease in upward LW exitance, W m-2. Input axes: level (top first), band, ..."""
    require(tau_abs.shape[:2] == (len(profile_k), 16) and np.all(tau_abs >= 0)
            and np.isfinite(tau_abs).all(), "invalid absorption cube")
    mu, weights = nodes(0., 1., order=order)
    contrast = thermal_spectrum(surface_k)[:, None] - thermal_spectrum(profile_k)
    contrast = contrast.T.reshape((*tau_abs.shape[:2],) + (1,)*(tau_abs.ndim-2))
    over = np.cumsum(tau_abs, axis=0) - tau_abs
    delta = np.zeros(tau_abs.shape[1:])
    for angle, q in zip(mu, weights):
        emissivity = -np.expm1(-tau_abs/angle)
        delta += 2*q*angle*np.sum(contrast * emissivity * np.exp(-over/angle), axis=0)
    return delta.sum(axis=0)
