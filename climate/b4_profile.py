"""Build the 16-band cumulative absorption diagnostic from a verified private bundle."""
from pathlib import Path
import sys
import argparse
import csv
import netCDF4
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from b4 import controls, write_csv
from budget import DAYS, WEIGHT, sha
from native import P, SCHEMA
from optics import l47_edges, overlap
from thermal import thermal_spectrum
from vertical import require


def profile(bundle,annual):
    with (bundle/"bundle_manifest.csv").open(encoding="utf-8") as fp:
        checks = {r["file"]:r["sha256"] for r in csv.DictReader(fp)}
    edges = l47_edges(101325.)
    table = [dict(pressure_hPa=p/100.) for p in edges]
    for year in (536,540):
        path = f"V1/{year}_H30/strat_aerosol_ir_{year}.nc"
        p = bundle/"candidates"/path
        require(sha(p)==checks[path],"candidate changed")
        with netCDF4.Dataset("v1",memory=p.read_bytes()) as ds:
            require(ds.schema==SCHEMA and ds.thermal_branch=="V1","wrong branch")
            x = np.asarray(ds["ext"][:]*(1-ds["ssa"][:]))
            np.testing.assert_allclose(P,ds["p_lim"][:],atol=1.e-8,rtol=0)
        swt = thermal_spectrum(250.)
        src = np.einsum("bilm,b,l,m->i",x,swt/swt.sum(),WEIGHT,DAYS/DAYS.sum())
        actual = overlap(P,edges) @ src
        low = controls(annual,year)[0]*src.sum()
        for mode,tau in (("low",low),("native",actual)):
            np.testing.assert_allclose(tau.sum(),src.sum(),atol=1.e-12,rtol=0)
            cumulative = np.r_[0.,np.cumsum(tau)/src.sum()*100]
            for row,val in zip(table,cumulative):
                row[f"{mode}_{year}_pct"] = val
    write_csv(bundle/"profile.csv",table)


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundle",type=Path)
    ap.add_argument("annual",type=Path)
    a = ap.parse_args()
    profile(a.bundle,a.annual)
