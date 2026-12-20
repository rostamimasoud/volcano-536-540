"""Independent angular integral and band-weight sensitivity. Requires SciPy."""
import argparse
import csv
from pathlib import Path
import sys
import netCDF4
import numpy as np
from scipy.special import expn
sys.path.insert(0,str(Path(__file__).resolve().parent))
from b4 import EVENTS, V1_SHA, V2_SHA, controls, write_csv
from native import P, inputs, independent_overlap
from optics import l47_edges
from thermal import (band_fields, clean_table, thermal_spectrum, spectral_exitance,
                     nodes, lw_response)
from budget import mean, sha, WEIGHT, REGIONS
from vertical import require


def integral(tau, profile, bottom=288.15):
    """Exact angular integral for piecewise constant sources by interface differencing."""
    require(tau.shape[:2] == (len(profile),16) and np.all(tau>=0), "optical input")
    interface = np.cumsum(tau,axis=0)
    transmission = 2*expn(3,interface)
    levels = thermal_spectrum(np.r_[profile,bottom]).T
    jumps = np.diff(levels,axis=0)
    return np.einsum("kb,kb...->...",jumps,1-transmission)


def gap_fraction(temp):
    """Fraction of first band and of the full LW interval below 100 cm^-1, in exitance."""
    nu,w = nodes(10.,100.,order=32)
    missing = np.sum(w*spectral_exitance(nu,temp))
    full = thermal_spectrum(temp)
    return [100*missing/(missing+full[0]),100*missing/(missing+full.sum())]


def checks(a):
    results = []
    grid = independent_overlap(P,l47_edges(101325.))
    with (a.bundle/"fixed_profile_lw.csv").open(encoding="utf-8") as f:
        base = {(int(d["event"]),d["thermal"],d["region"]):d for d in csv.DictReader(f)
                if d["period"]=="ANNUAL"}
    for year,case in EVENTS.items():
        lat,r,source,_ = inputs(a.optics,case,a.crosswalk)
        low,temperature,_ = controls(a.annual,year)
        for version,path,digest in (("V1",a.v1,V1_SHA),("V2",a.v2,V2_SHA)):
            require(sha(path)==digest,"bad table")
            with netCDF4.Dataset("a",memory=path.read_bytes()) as ds:
                table,_ = clean_table(ds,version)
            for tw in (215.,250.,288.15):
                absorb = band_fields(table,r[...,:12],source[...,:12],temperature=tw)[1]
                out = np.einsum("ki,bijm->kbjm",grid,absorb)
                bottom = low[:,None,None,None]*absorb.sum(axis=1)
                upper,lower = (integral(a,temperature) for a in (out,bottom))
                fi = gap_fraction(tw)
                errors = None
                if tw==250.:
                    errors = max(float(np.abs(lw_response(x,temperature,order=32)-y).max())
                                 for x,y in ((out,upper),(bottom,lower)))
                    require(errors < 2e-4,"angular check")
                for reg in REGIONS:
                    u = mean(upper[lat,:],reg)
                    b = mean(lower[lat,:],reg)
                    if errors is not None:
                        ref = base[year,version,reg]
                        require(max(abs(b-float(ref["low_Wm2"])),abs(u-float(ref["native_Wm2"])))
                                < 2e-4,"angular means")
                    results.append(dict(event=year,thermal=version,weight_K=tw,region=reg,
                        low_E3_Wm2=b,native_E3_Wm2=u,delta_E3_Wm2=u-b,
                        max_angle32_error_Wm2=errors,
                        missing_first_band_blackbody_pct=fi[0],missing_LW_blackbody_pct=fi[1]))
    write_csv(a.bundle/"thermal_check.csv",results)
    print("Confirmed fixed-profile angular integral. Tested 3 within-band temperature weights.")


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    for key in ("optics","annual","crosswalk","v1","v2","bundle"):
        ap.add_argument("--"+key,type=Path,required=True)
    checks(ap.parse_args())
