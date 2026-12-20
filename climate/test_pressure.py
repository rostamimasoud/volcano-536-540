"""Analytic tests only. Never read simulated temperature fields."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from pressure import APPROX, DIRECT, GRID, LEVELS, Month, assemble, compare, remap


C = json.loads((HERE / "reference/l47.json").read_text(encoding="utf-8"))
A, B = (np.array(C[k]) for k in ("hyam", "hybm"))
LAT = np.degrees(np.arcsin(np.polynomial.legendre.leggauss(96)[0]))[::-1]
LON = 1.875 * np.arange(192)
DAYS = (31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def kelvin(pa):
    return 250. + 5 * np.log(pa / 10000.)


def native(ps):
    return kelvin(A[:, None, None] + B[:, None, None] * ps)


def series(year, role, method=DIRECT, **changes):
    return dict(dict(year=year, iaero=role, volcanic=role == 8, lat=LAT, lon=LON,
                     statistic="monthly_mean", units="K", method=method,
                     levels=LEVELS if method == DIRECT else range(1, 48)), **changes)


def example(year, role, vary=True):
    background = 260. if year == 536 else 273.
    def frames():
        for i, days in enumerate(DAYS):
            x = np.ma.array(np.full((6, *GRID), background), mask=False)
            if role == 8:
                x -= (4. if year == 536 else 1.)
                if i == 5 and year == 540:
                    x += np.sin(np.deg2rad(LAT[:, None])) ** 2
            if vary and i == 5 and role == 9 and year == 540:
                x[0, :, :96] = np.ma.masked
                x[1, 0, :] = np.ma.masked
            yield Month(year * 100 + i + 1, days, x)
    return assemble(frames(), **series(year, role))


class Pressure(unittest.TestCase):
    def test_log_pressure_and_topography(self):
        ps = np.full(GRID, 101325.)
        ps[:, 0] = 70000.
        ps[:, 1] = 45000.
        ps[:, 2] = 85001.  # below the lowest model midpoint, still above ground
        out = remap(native(ps), ps, A, B)
        for i, hpa in enumerate(LEVELS):
            bad = hpa * 100 > A[-1] + B[-1] * ps
            np.testing.assert_array_equal(out.mask[i], bad)
            np.testing.assert_allclose(out[i].compressed(), kelvin(100 * hpa),
                                       atol=1e-12, rtol=0)
        self.assertTrue(out.mask[0, :, 2].all())

    def test_exact_node_and_missing_neighbor(self):
        ps = np.full(GRID, 100000.)
        a = np.arange(1, 48) * 2000.
        t = np.ma.array(kelvin(a[:, None, None]) + np.zeros(GRID), mask=False)
        t[3] = np.ma.masked
        t[42] = np.ma.masked
        out = remap(t, ps, a, A * 0)
        self.assertTrue(out[0].mask.all())  # 850 brackets 840 and missing 860
        self.assertFalse(out[3].mask.any())  # 100 exactly, missing 80
        self.assertTrue(out[5].mask.all())  # 10 above model top
        np.testing.assert_allclose(out[3], 250.)

    def test_complex_coefficients_rejected_before_conversion(self):
        with self.assertRaisesRegex(ValueError, "complex"):
            remap(np.full((47, *GRID), 240 + 2j), np.full(GRID, 100000.), A, B)

    def test_spectra_are_not_grids(self):
        for t in (np.zeros((47, 2080, 2)), np.zeros((96, 192)), np.zeros((47, *GRID))):
            with self.assertRaises(ValueError):
                remap(t, np.full(GRID, 100000.), A, B)

    def test_four_native_grids_and_independent_backgrounds(self):
        runs = []
        for i, (year, role, value) in enumerate(((536, 8, -2), (536, 9, 0),
                                                 (540, 8, 8), (540, 9, 9))):
            ps = np.full(GRID, 101325. - 800 * i)
            if i == 1:
                ps[:48] = 75000.
            t = native(ps) + value
            frames = (Month(year * 100 + m + 1, day, t, ps, A, B)
                      for m, day in enumerate(DAYS))
            runs.append(assemble(frames, **series(year, role, APPROX)))
        for level in LEVELS:
            out = compare(runs, level, "annual")
            np.testing.assert_allclose(out["region_fraction_by_month"], .5 if level == 850 else 1.)
            for key, expected in (("delta536", -2.), ("delta540", -1.), ("delta_delta", 1.)):
                self.assertAlmostEqual(out[key]["region_mean"], expected)
                np.testing.assert_allclose(out[key]["map"].compressed(), expected,
                                           rtol=0, atol=1e-12)

    def test_coordinate_guards(self):
        ps = np.full(GRID, 101325.)
        t = native(ps)
        for bad in ((ps / 100, A, B), (ps, A[::-1], B[::-1]), (ps, A, B[:-1]),
                    (ps, A * np.nan, B), (ps, A, B + 1)):
            with self.assertRaises(ValueError):
                remap(t, *bad)

    def test_monthly_approximation(self):
        ps = np.full(GRID, 101325.)
        t = native(ps)
        frames = (Month(53601 + i, day, t, ps, A, B) for i, day in enumerate(DAYS))
        data = assemble(frames, **series(536, 8, APPROX))
        self.assertEqual(data.method, APPROX)
        for hpa, layer in zip(LEVELS, data.levels):
            np.testing.assert_allclose(layer.field, kelvin(100 * hpa), atol=1e-12, rtol=0)

    def test_refuse_snapshots_and_wrong_order(self):
        for bad, reason in ((dict(statistic="snapshot"), "monthly means"),
                            (dict(levels=LEVELS[::-1]), "top-first"),
                            (dict(units="degC"), "monthly means"),
                            (dict(volcanic=False), "experiment")):
            with self.assertRaisesRegex(ValueError, reason):
                assemble([], **series(536, 8, **bad))

    def test_incomplete_or_wrong_month(self):
        x = np.full((6, *GRID), 240.)
        for frames in ([], [Month(53602, 29, x)], [Month(53601, 31, x)],
                       [Month(53601, 31, x, np.full(GRID, 100000.))]):
            with self.assertRaises(ValueError):
                assemble(frames, **series(536, 9))


class CommonSupport(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = tuple(example(y, r) for y in (536, 540) for r in (8, 9))

    def test_calendar_and_separate_controls(self):
        for season, days in (("annual", 366), ("JJA", 92)):
            out = compare(self.runs, 100, season)
            self.assertAlmostEqual(out["delta536"]["region_mean"], -4.)
            self.assertAlmostEqual(out["delta540"]["region_mean"], -1 + 10 / days)
            self.assertAlmostEqual(out["delta_delta"]["region_mean"], 3 + 10 / days)
            np.testing.assert_allclose(out["delta_delta"]["map"],
                                       out["delta540"]["map"] - out["delta536"]["map"])
            np.testing.assert_allclose(out["delta_delta"]["zonal"],
                                       3 + np.sin(np.deg2rad(LAT)) ** 2 * 30 / days)

    def test_shared_support_and_map_coverage(self):
        out = compare(self.runs, 850, "JJA")
        np.testing.assert_allclose(out["region_fraction_by_month"], [.5, 1., 1.])
        self.assertAlmostEqual(out["delta_delta"]["region_mean"], 3 + 10 / 92)
        for label in ("delta536", "delta540", "delta_delta"):
            self.assertTrue(out[label]["map"].mask[:, :96].all())
            self.assertFalse(out[label]["map"].mask[:, 96:].any())
            self.assertFalse(out[label]["zonal"].mask.any())
        p = compare(self.runs, 500, "annual")
        self.assertTrue(p["delta536"]["zonal"].mask[0])
        self.assertEqual(p["longitude_fraction_by_month"][5, 0], 0.)

    def test_region_only_filters_mean(self):
        north = np.broadcast_to(LAT[:, None] >= 30., GRID)
        out = compare(self.runs, 100, "JJA", north)
        self.assertGreater(out["delta_delta"]["region_mean"], 3 + 10 / 92)
        self.assertFalse(out["delta_delta"]["map"].mask.any())
        with self.assertRaises(ValueError):
            compare(self.runs, 850, "JJA", np.broadcast_to(LON < 180, GRID))

    def test_mismatched_methods_experiments_and_dates(self):
        a, b, c, d = self.runs
        for bad in (replace(d, method=APPROX), b,
                    replace(d, levels=tuple(replace(x, days=(31, 28) + DAYS[2:])
                                            for x in d.levels))):
            with self.assertRaises(ValueError):
                compare((a, b, c, bad), 50, "annual")


if __name__ == "__main__":
    unittest.main()
