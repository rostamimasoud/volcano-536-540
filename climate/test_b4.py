"""Manufactured optics and energy tests. No model data or solver is run."""
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from budget import LAT, mean
from native import P, independent_overlap
from optics import overlap, l47_edges
from reader_cases import combine, expected
from thermal import (LIMITS, band_fields, clean_table, lw_response, nodes,
                     spectral_exitance, standard_profile, thermal_spectrum, wavelength)
from thermal_check import integral, gap_fraction


class Thermal(unittest.TestCase):
    def setUp(self):
        self.w = np.array([.2,.5,.55,3.,8.,19.,100.])
        self.radius = np.array([.1,.5])
        self.x = np.array([.25,.39,.5])
        self.t = np.array([.57,.23,0.])

    def test_constant_ratio_and_albedo(self):
        e = np.ones((7,2))*3.
        tau,ab = band_fields((self.w,self.radius,e,e/4),self.x,self.t)
        np.testing.assert_allclose(tau,np.broadcast_to(self.t,tau.shape),atol=2e-15)
        np.testing.assert_allclose(ab,.25*tau,atol=2e-15)

    def test_bilinear_product_and_divisor(self):
        e = 1 + np.outer(self.w,[.12,.04])
        a = np.outer(self.w,[.003,.007])
        d = (self.w,self.radius,e,a)
        tau,ab = band_fields(d,self.x,self.t)
        for i in (0,5,15):
            wn,q = nodes(*LIMITS[i:i+2],1e4/self.w,order=24)
            w = q*spectral_exitance(wn,250.)
            for j,x in enumerate(self.x):
                den = np.interp(x,self.radius,wavelength(self.w,e,.525)[0])
                values = [np.array([np.interp(x,self.radius,row) for row in wavelength(self.w,y,1e4/wn)])
                          for y in (e,a)]
                ref = values[0] * self.t[j]/den
                self.assertAlmostEqual(tau[i,j],np.average(ref,weights=w),places=12)
                self.assertAlmostEqual(ab[i,j],np.average(ref*(1-values[1]),weights=w),places=12)

    def test_radius_rejection(self):
        with self.assertRaisesRegex(ValueError,"radius"):
            band_fields((self.w,self.radius,np.ones((7,2)),np.zeros((7,2))),self.x+.01,self.t)

    def test_wavelength_limits(self):
        with self.assertRaisesRegex(ValueError,"extrapolation"):
            wavelength(self.w,np.ones((7,2)),1000.)

    def test_v2_preprocessing(self):
        raw = dict(reff=np.array([.005,.02,.03]),wl=np.array([.2,100.]),
                   extrat=np.array([[-1.,-.3,2.],[1.,2.,3.]]),
                   ssa=np.array([[1.,-.2,1.1],[1.,.4,.5]]),ecs=np.array([-1.,1.,1.]),
                   vol_unit=np.ones(3),sad_unit=np.ones(3))
        (_,r,e,a), detail = clean_table(raw,"V2")
        np.testing.assert_array_equal(r,[.02,.03])
        self.assertEqual(detail["negative_extinction"],1)
        self.assertEqual(detail["clipped_albedo"],2)
        self.assertEqual(e[0,0],0.)
        np.testing.assert_array_equal(a[0],[0.,1.])

    def test_planck_normalization(self):
        wn,q = nodes(.0001,15000.,order=160)
        for t in (215.,250.,288.15):
            full = np.sum(q*spectral_exitance(wn,t))
            self.assertAlmostEqual(full/(5.670374419e-8*t**4),1.,places=9)
            self.assertLess(thermal_spectrum(t).sum(),full)
            frac,all_lw = gap_fraction(t)
            self.assertTrue(0 < all_lw < frac < 5)

    def test_lw_limits(self):
        x = np.zeros((2,16,2,3))
        np.testing.assert_array_equal(lw_response(x,[200.,210.]),np.zeros((2,3)))
        x[...] = 1.
        np.testing.assert_allclose(lw_response(x,[288.15]*2),0.,atol=1.e-12)
        x[0] = 100.
        ref = (thermal_spectrum(288.15)-thermal_spectrum(220.)).sum()
        np.testing.assert_allclose(lw_response(x,[220.,280.]),ref,atol=1e-10,rtol=0)
        with self.assertRaises(ValueError):
            lw_response(-x,[210.,250.])

    def test_exact_angle_crosscheck(self):
        tau = np.geomspace(1e-4,1.,16)[None,:,None,None] * np.ones((5,16,2,3))
        temperatures = np.array([210.,230.,200.,260.,275.])
        f = lw_response(tau,temperatures,order=256)
        np.testing.assert_allclose(f,integral(tau,temperatures),atol=1.e-7,rtol=0)
        self.assertTrue((f>0).all())

    def test_profile(self):
        from optics import reference_pa
        p = reference_pa(np.array([0.,11.,20.,32.,39.]))
        np.testing.assert_allclose(standard_profile(p),[288.15,216.65,216.65,228.65,248.25])


class Reader(unittest.TestCase):
    def test_cumulative_basis(self):
        for ps in (101325,70000,45000,32000):
            dst = l47_edges(ps)
            m = independent_overlap(P,dst)
            np.testing.assert_allclose(m,overlap(P,dst),rtol=0,atol=4.e-14)
            self.assertTrue(np.min(m)>=0)
            self.assertAlmostEqual(m[:,0].sum(),1.)
            self.assertEqual(m[:,-1].sum(),float(ps>P[-1]))

    def test_mixed_background(self):
        bg = np.tile(np.repeat([.1,.5,.3,.07],[14,14,14,16]),(2,1))
        a = np.zeros_like(bg)
        a[0,:] = np.repeat([.2,.12,.048,.04],[14,14,14,16])
        y = combine(bg,a)
        np.testing.assert_allclose(y[0,[0,14,28,42]],[.3,.17/.3,.063/.17,.11])
        np.testing.assert_array_equal(y[1],bg[1])

    def test_pure_absorption_and_vacuum(self):
        inc = np.zeros((1,58))
        inc[:,:14] = 1.
        np.testing.assert_array_equal(combine(0*inc,inc),inc)
        np.testing.assert_array_equal(combine(0*inc,0*inc),0*inc)

    def test_boundary_and_direction(self):
        sw = np.zeros((14,70,2))
        sw[:,0,1]=.12
        lw = np.zeros((16,70,2))
        lw[:,0,1]=.04
        result = expected(P,101325,np.array([.5,.5]),sw,(sw>0)*.8,(sw>0)*.7,
                          lw,(lw>0)*.25,np.zeros((47,58)))
        self.assertAlmostEqual(result[:,0].sum(),.06)
        self.assertGreater(np.argmax(result[:,0]),23)
        active = result[:,0]>0
        np.testing.assert_allclose(result[active,14],.8)
        np.testing.assert_allclose(result[active,28],.7)
        self.assertAlmostEqual(result[:,42].sum(),.015)

    def test_summer_area_integral(self):
        y = np.zeros((96,12))
        y[:,5]=np.sin(np.radians(LAT))**2
        self.assertAlmostEqual(mean(y,window="JJA"),10/92)
        self.assertAlmostEqual(mean(y),10/366)


if __name__=="__main__":
    unittest.main()
