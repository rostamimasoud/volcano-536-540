"""Offline pressure and extinction diagnostics. All layer offsets in Python are zero-based."""
import json
from pathlib import Path

import numpy as np


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def column(surface_pa):
    """Use the archived hybrid coefficients. Uniform T and Rd/g cancel in a fraction."""
    path = Path(__file__).with_name("reference") / "l47.json"
    c = json.loads(path.read_text(encoding="utf-8"))
    mid, half = (np.array(c["hya" + k]) + np.array(c["hyb" + k]) * surface_pa
                 for k in ("m", "i"))
    require(len(mid) == 47 and len(half) == 48 and np.all(np.diff(mid) > 0)
            and np.all(half[1:] > mid) and np.all(half[:-1] < mid), "invalid L47 grid")
    return mid, np.diff(half) / mid


def lookup(mid, edges):
    """Carry the cursor down the column. Equality stays in the previous layer."""
    require(len(edges) >= 2 and np.all(np.isfinite(edges)), "invalid pressure bounds")
    require(np.all(np.diff(mid) > 0) and np.all(np.isfinite(mid)), "midpoints out of order")
    cursor = 0
    result = []
    for p in mid:
        while cursor < len(edges) - 2 and p > edges[cursor + 1]:
            cursor += 1
        result.append(cursor)
    return np.array(result, dtype=int)


def cap40(edges, extinction):
    """Propose a fixed-size lookup layout in memory. Do not emit a forcing file."""
    require(len(edges) == 41 and np.all(np.diff(edges) < 0) and edges[-1] > 0,
            "expected 41 decreasing positive interfaces")
    require(extinction.shape[0] == 40 and np.all(np.isfinite(extinction))
            and np.all(extinction >= 0), "invalid extinction array")
    require(not np.any(extinction[:2]), "cannot merge non-empty bottom bins")
    # Merge the two empty bottom bins, preserving the original outer boundary.
    # Use the freed slot above the highest source bin, where ordinary reversal leaks.
    new_edges = np.r_[0.0, edges[:1:-1], edges[0]]
    # -1 denotes a transparent cap, not an index into the old layer vector.
    source = np.r_[-1, np.arange(39, 0, -1)]
    require(len(new_edges) == 41 and np.all(np.diff(new_edges) > 0), "cap geometry")
    return new_edges, source


def interval_reference(mid, edges):
    """Direct physical containment in the original descending grid. Outside is transparent."""
    count = ((mid[:, None] <= edges[:-1]) & (mid[:, None] > edges[1:]))
    require(np.all(count.sum(axis=1) <= 1), "overlapping pressure intervals")
    return np.where(count.any(axis=1), count.argmax(axis=1), -1)


def project(extinction, index):
    """Sample layer-first vectors. The sentinel must never wrap to the final source bin."""
    require(np.all((index >= -1) & (index < len(extinction))), "bad layer")
    profile = extinction[np.maximum(0, index)].copy()
    profile[index == -1] = 0
    return profile


def normalize(profile, dz, aod):
    """Replay the extinction step only. A zero profile cannot recover nonzero AOD."""
    require(profile.shape == (len(dz),) + aod.shape, "incompatible column dimensions")
    require(np.all(np.isfinite(profile)) and np.all(profile >= 0)
            and np.all(np.isfinite(aod)) and np.all(aod >= 0)
            and np.all(np.isfinite(dz)) and np.all(dz > 0), "invalid optical inputs")
    weighted = profile * dz.reshape((len(dz),) + (1,) * aod.ndim)
    total = weighted.sum(axis=0)
    factor = np.divide(aod, total, out=np.ones_like(total, dtype=float), where=total > 0)
    return weighted * factor, (aod > 0) & (total == 0)


def sw_fraction(z, ext, wave, lat_map):
    """Independent source check under the archived nearest-wavelength SW convention."""
    require(np.array_equal(z, np.arange(5., 40., .5)), "unexpected source altitude")
    # At the converter's reference pressure relation, 250 hPa falls between 10 and 10.5 km.
    pressure = 101325. * (288.15 / (288.15 - .0065 * 1000 * z[:12])) ** (
        9.80665 * .0289644 / (8.3144598 * -.0065))
    require(pressure[10] > 25000 > pressure[11], "pressure threshold moved")
    wn = np.array([820, 2600, 3250, 4000, 4650, 5150, 6150, 7700, 8050, 12850,
                   16000, 22650, 29000, 38000, 50000])
    centre = np.roll(5000 / wn[:-1] + 5000 / wn[1:], -1)
    bands = np.abs(wave[None, :] - centre[:, None]).argmin(axis=1)
    def integral(values):
        return (.5 * values.sum(axis=2)).transpose(2, 1, 0)[bands][:, lat_map, :]
    total = integral(ext)
    upper = integral(ext[:, :, z >= 10.5, :])
    return total, np.divide(upper, total, out=np.zeros_like(total), where=total > 0)
