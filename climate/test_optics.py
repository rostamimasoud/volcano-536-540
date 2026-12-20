"""Manufactured conservation and spectroscopy tests. No archives or downloads."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from optics import (band_average, check_moments, event_mean, l47_edges, lut_at,
                    moments, overlap, reference_pa, time_probe, transfer)


class Conservative(unittest.TestCase):
    def test_known_split(self):
        # A bin of constant optical mass per log pressure divides in half at its geometric mean.
        src = np.array([10., 40., 160.])
        dst = np.array([0., 20., 80., 220.])
        matrix = overlap(src, dst)
        np.testing.assert_allclose(matrix, [[.5, 0], [.5, .5], [0, .5]])
        np.testing.assert_allclose(transfer(matrix, np.array([2., 6.])), [1, 4, 3])

    def test_threshold_crossing(self):
        src = np.array([12500., 50000.])
        dst = np.array([0., 15000., 30000., 70000.])
        self.assertAlmostEqual(overlap(src, dst, 25000.).sum(), .5)
        self.assertAlmostEqual(overlap(src, dst, 12500.).sum(), 0)
        self.assertAlmostEqual(overlap(src, dst, 50000.).sum(), 1)

    def test_no_hidden_terrain_renormalization(self):
        w = overlap([100., 400.], [0., 200.])
        self.assertAlmostEqual(w.sum(), .5)
        with self.assertRaisesRegex(ValueError, "loss outside"):
            check_moments(w, moments(np.array([.5]), np.array([.6])))
        check_moments(w, moments(np.zeros(1), np.ones(1)))

    def test_optical_moments(self):
        t, s, g = np.array([.3, .2]), np.array([1., .25]), np.array([.6, -.2])
        m = moments(t, s, g)
        w = overlap([10., 40., 100.], [0., 120.])
        self.assertAlmostEqual(transfer(w, m["scattering"])[0], .35)
        self.assertAlmostEqual(transfer(w, m["absorption"])[0], .15)
        self.assertAlmostEqual(transfer(w, m["scattering_g"])[0], .17)
        check_moments(w, m)

    def test_invalid_edges(self):
        for src in ([100, 0], [0, 1], [1, 1], [2, np.inf], [-1, 2]):
            with self.assertRaises(ValueError):
                overlap(src, [0, 100.])
        with self.assertRaises(ValueError):
            overlap([1,2], [1,0])

    def test_l47_support(self):
        for ps in (101325., 70000., 45000.):
            layer = l47_edges(ps)
            self.assertEqual(len(layer), 48)
            self.assertEqual(layer[-1], ps)
            np.testing.assert_allclose(overlap([297, 5000, 25000, 36000], layer).sum(axis=0), 1.)
        self.assertGreater(reference_pa(10.), 25000)
        self.assertLess(reference_pa(10.5), 25000)

    def test_optical_ranges(self):
        for t,s,g in [(-.01,.1,.3), (.2,-.1,.5), (.2,1.01,.2), (.2,.9,1.01)]:
            with self.assertRaises(ValueError):
                moments(np.array([t]), np.array([s]), np.array([g]))


class SpectralAndTime(unittest.TestCase):
    def setUp(self):
        self.wl, self.r = np.array([.4, .55, 1.]), np.array([.1,.4])
        self.lut = self.wl[:, None] + 2*self.r[None, :]

    def test_linear_interpolation(self):
        val = lut_at(self.wl, self.r, self.lut, .525, np.array([.2]))
        self.assertAlmostEqual(val[0], .925)
        with self.assertRaises(ValueError):
            lut_at(self.wl, self.r, self.lut, .2, self.r)

    def test_normalization_does_not_imply_equal_inputs(self):
        ratio = np.array([[1.6, 1.6], [1., 1.], [.9,.9]])
        q525 = np.array([.11, .22])
        q550 = q525 / lut_at(self.wl, self.r, ratio, .525, self.r)
        np.testing.assert_allclose(q550, [.1,.2])
        self.assertFalse(np.allclose(q525, q550))

    def test_clipped_average(self):
        y = band_average(self.wl, self.r, self.lut, .6, 1.2)
        np.testing.assert_allclose(y, .8 + 2*self.r)
        with self.assertRaises(ValueError):
            band_average(self.wl, self.r, self.lut, 1.1, 1.2)

    def test_area_and_days(self):
        x = np.zeros((96, 12))
        x[:48, 1] = 2.
        self.assertAlmostEqual(event_mean(x), 29/366)
        with self.assertRaises(ValueError):
            event_mean(x.T)

    def test_zero_previous_month(self):
        q = (np.array([0., 1.]), np.array([0., .8]), np.array([0., .5]))
        weighted, raw = time_probe(q, .5)
        self.assertAlmostEqual(raw["extinction"][0], weighted["extinction"][0])
        self.assertAlmostEqual(raw["scattering"][0], .5*weighted["scattering"][0])
        self.assertAlmostEqual(raw["scattering_g"][0], .25*weighted["scattering_g"][0])
        self.assertAlmostEqual(raw["absorption"][0]-weighted["absorption"][0], .2)

    def test_endpoints(self):
        q = (np.array([.4, .2]), np.array([.2, .9]))
        for alpha in (0., 1.):
            a, b = time_probe(q, alpha)
            for key in a:
                np.testing.assert_array_equal(a[key], b[key])
        with self.assertRaises(ValueError):
            time_probe(q, 1.1)


if __name__ == "__main__":
    unittest.main()
