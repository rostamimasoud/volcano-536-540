"""Deterministic tests using no unpublished research inputs."""
from dataclasses import replace
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from paired import Monthly, domain_mean, double_difference, net_toa, validate
from vertical import cap40, column, interval_reference, lookup, normalize, project


class Placement(unittest.TestCase):
    def setUp(self):
        self.edges = np.geomspace(54020.48340669151, 297.1238893507665, 41)
        self.ext = np.r_[0., 0., 0., np.arange(1., 38.)]

    def test_strict_equality(self):
        self.assertEqual(list(lookup([1, 2, 3, 4, 5], [0, 2, 4, 6])), [0, 0, 1, 1, 2])

    def test_historical_cursor(self):
        for ps, first in [(101325, 34), (70000, 38), (45000, 48)]:
            mid, _ = column(ps)
            self.assertEqual(lookup(mid, self.edges).tolist(), [0]*(first-1) + [39]*(48-first))

    def test_cap_and_intervals(self):
        bounds, source = cap40(self.edges, self.ext)
        for ps in (101325, 70000, 45000):
            mid, _ = column(ps)
            x = project(self.ext, source[lookup(mid, bounds)])
            np.testing.assert_array_equal(x, project(self.ext, interval_reference(mid, self.edges)))
            self.assertEqual(x[0], 0)
            self.assertGreater(project(self.ext, 39-lookup(mid, self.edges[::-1]))[0], 0)

    def test_no_discarding_active_material(self):
        self.ext[1] = 1.e-15
        with self.assertRaises(ValueError):
            cap40(self.edges, self.ext)

    def test_bad_coordinate(self):
        with self.assertRaises(ValueError):
            lookup([100, 50], self.edges)
        with self.assertRaises(ValueError):
            cap40(self.edges[::-1], self.ext)

    def test_renormalization_cannot_restore_empty_shape(self):
        tau, lost = normalize(np.array([[0., 3., 4.], [0., 5., 0.]]), np.ones(2),
                              np.array([.5, .7, 0.]))
        np.testing.assert_array_equal(lost, [True, False, False])
        np.testing.assert_allclose(tau.sum(axis=0), [0., .7, 0.])


def sample(y, role, value):
    lat = np.degrees(np.arcsin(np.polynomial.legendre.leggauss(96)[0]))[::-1]
    return Monthly(y, role, role==8, tuple(y*100+m for m in range(1,13)),
                   (31,29,31,30,31,30,31,31,30,31,30,31), lat, 1.875*np.arange(192),
                   "tas", "K", "monthly_mean", np.full((12,96,192), float(value)))


class Paired(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = (sample(536,8,276), sample(536,9,280), sample(540,8,280), sample(540,9,281))

    def test_distinct_baselines(self):
        a, b, d = double_difference(*self.runs)
        self.assertTrue((a == -4).all() and (b == -1).all() and (d == 3).all())

    def test_wrong_control(self):
        a, b, c, d = self.runs
        with self.assertRaises(ValueError):
            double_difference(a, replace(b, iaero=8), c, d)

    def test_order_and_calendar(self):
        a, b, c, d = self.runs
        for wrong in [replace(b, lat=b.lat[::-1]), replace(b, yyyymm=b.yyyymm[::-1]),
                      replace(b, lon=np.roll(b.lon, 1)), replace(b, statistic="end_of_month"),
                      replace(b, units="C"), replace(b, days=(31,28)+b.days[2:])]:
            with self.assertRaises(ValueError):
                double_difference(a, wrong, c, d)

    def test_gaussian_and_calendar_weights(self):
        t = self.runs[0]
        x = np.zeros_like(t.field)
        # Integral mean of sin(latitude)^2 is 1/3.
        x[5] = np.sin(np.radians(t.lat[:, None]))**2
        jja, coverage = domain_mean(x, t, "JJA")
        annual, _ = domain_mean(x, t, "annual")
        self.assertAlmostEqual(jja, 10/92)
        self.assertAlmostEqual(annual, 10/366)
        np.testing.assert_allclose(coverage, 1.)

    def test_common_mask_and_zero_coverage(self):
        masked = []
        for v in self.runs:
            m = np.ma.array(v.field, mask=np.zeros(v.field.shape, bool))
            m.mask[:, :48] = True
            masked.append(replace(v, variable="ta", pressure_hpa=850, field=m))
        _, _, d = double_difference(*masked)
        val, coverage = domain_mean(d, masked[0], "JJA")
        self.assertEqual(round(val,10), 3)
        np.testing.assert_allclose(coverage, .5)
        with self.assertRaises(ValueError):
            domain_mean(d, masked[0], "JJA", np.ma.getmaskarray(masked[0].field)[0])
        masked[-1].field.mask[:, 48] = True
        with self.assertRaises(ValueError):
            double_difference(*masked)

    def test_flux_sign_and_identity(self):
        sw = replace(sample(536,8,10), variable="toa_sw_net_down", units="W m-2")
        lw = replace(sample(536,8,-8), variable="toa_lw_net_down", units="W m-2")
        self.assertTrue((validate(net_toa(sw, lw)) == 2).all())
        with self.assertRaises(ValueError):
            net_toa(sw, replace(lw, variable="outgoing_longwave"))
        with self.assertRaises(ValueError):
            net_toa(sw, replace(lw, iaero=9))


if __name__ == "__main__":
    unittest.main()
