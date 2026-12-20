"""Build private 70-cell forcing candidates and independently check their diagnostics."""
import argparse
import csv
import json
from pathlib import Path
import sys
import netCDF4 as nc
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from budget import HASHES, history, mean, sha
from native import (P, SCHEMA, DIGEST, inputs, archived, package, placement, solar_check)
from audit import EVENTS, REF
from optics import l47_edges, overlap, transfer
from thermal import band_fields, clean_table, lw_response, standard_profile
from vertical import column, lookup, require

V2_SHA = "0319b319b8eda47b8f8c3380fa42902d3af12d68811213cc784ea4fb57eb0c25"
V1_SHA = json.loads((REF/"spectral_sources.json").read_text())["eva_Mie_lookuptables.nc"]


def write_csv(p, rows):
    with p.open("x", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]),lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def controls(annual,event):
    """Pattern of the documented bin-40 failure in a single standard column."""
    old = archived(annual,event,"ir")
    mid, dp_over_p = column(101325)
    profile = standard_profile(mid)
    picked = lookup(mid,old["p_lim"])
    require(set(picked)=={0,39} and np.all(old["ext"][:,0]==0) and
            np.all(old["ext"][:,39]>0), "unexpected historical shape")
    weights = (picked==39)*dp_over_p*profile
    old_abs = (old["ext"]*(1-old["ssa"])).sum(axis=1)
    return weights/weights.sum(),profile,old_abs


def diagnostics(event,version,tau_abs,shape,temp):
    """Compare two placements at identical column absorption, then check angular convergence."""
    target = transfer(overlap(P,l47_edges(101325)),tau_abs)
    low = shape[:,None,None,None]*tau_abs.sum(axis=0)
    np.testing.assert_allclose(target.sum(axis=0),low.sum(axis=0),atol=1.e-12,rtol=0)
    good, bad = [lw_response(x,temp,order=32) for x in (target,low)]
    diff = max(float(abs(lw_response(x,temp,order=64)-f).max())
               for x,f in ((target,good),(low,bad)))
    rows = []
    for window in ("ANNUAL","JJA"):
        for region in ("GLOBAL","NHET","TROP","SHET"):
            a,b = [mean(x,region,window) for x in (bad,good)]
            rows.append(dict(status="FIXED_PROFILE_LW_ONLY",event=event,thermal=version,
                             period=window,region=region,low_Wm2=a,native_Wm2=b,
                             placement_difference_Wm2=b-a))
    return rows,diff


def run(a):
    out = a.output.resolve()
    for k,p in vars(a).items():
        if k != "output":
            require(p.exists() and not out.is_relative_to(p.resolve() if p.is_dir()
                    else p.resolve().parent), "output must be outside inputs")
    out.mkdir(parents=True,exist_ok=False)
    library = {}
    record = dict(schema=SCHEMA, production_ready=False, runtime_tested=False,
                  optical_source="V1 D125 archived optical states", tables={}, events={},
                  archived_budget_inputs=HASHES)
    for version,path,digest in (("V1",a.v1,V1_SHA),("V2",a.v2,V2_SHA)):
        require(sha(path)==digest, "Mie table hash")
        with nc.Dataset("lut.nc", memory=path.read_bytes()) as d:
            library[version],detail = clean_table(d, version)
        record["tables"][version] = dict(sha256=digest,**detail)
    write_csv(out/"archived_budget.csv",history(a.fields536,a.fields540,a.budget))
    vertical, bands, flux, files = [], [], [], []
    for event,case in EVENTS.items():
        lat,r,source,solar = inputs(a.optics,case,a.crosswalk)
        details = record["events"][event] = dict(case=case,sw_column_error=solar_check(a.annual,event,solar),
                radius_um=[float(r.min()),float(r.max())], optics_sha256=DIGEST["optics/"+case+"_optical_state.npz"])
        low, temp, old_abs = controls(a.annual,event)
        vertical.extend(placement(event,"shared","SW",solar))
        by_version = {}
        for version,table in library.items():
            tau,absorb = band_fields(table,r,source)
            # Independent finer quadrature across all source radii and cells.
            fine = band_fields(table,r,source,order=16)
            err = max(float(np.max(abs(a-b))) for a,b in zip((tau,absorb),fine))
            require(err < 1.e-11, "unresolved thermal quadrature")
            del fine
            tau,absorb = (x[:,:,lat,:].swapaxes(0,1) for x in (tau,absorb))
            omega = np.divide(tau-absorb,tau,out=np.zeros_like(tau),where=tau>0)
            require(np.all((omega>=0)&(omega<=1)), "invalid integrated SSA")
            np.testing.assert_allclose(tau*(1-omega),absorb,atol=2e-15,rtol=0)
            vertical.extend(placement(event,version,"LW",(tau,omega)))
            for k,fields in (("sw",solar),("ir",(tau,omega))):
                files.extend(package(out/"candidates",case,version,k,fields,
                                     record["tables"][version]["sha256"]))
            responses,angular = diagnostics(event,version,absorb[..., :12],low,temp)
            require(angular < 0.002, "angular error exceeds test tolerance")
            flux.extend(responses)
            details[version] = dict(max_cell_quadrature_error=err,
                                    max_angle32_vs64_Wm2=angular)
            by_version[version] = absorb[..., :12].sum(axis=0)
            del tau,absorb,omega,fields
        for i in range(16):
            prior,x,y = [mean(v[i]) for v in (old_abs,by_version["V1"],by_version["V2"])]
            bands.append(dict(event=event,band=i+1,archived_input_abs=prior,
                              V1_reference_abs=x,V2_reference_abs=y,V2_minus_V1_pct=100*(y/x-1)))
        print("Candidate and radiative diagnostics complete for",event,flush=True)
    write_csv(out/"native_placement.csv",vertical)
    write_csv(out/"thermal_bands.csv",bands)
    write_csv(out/"fixed_profile_lw.csv",flux)
    write_csv(out/"bundle_manifest.csv",files)
    with (out/"diagnostics.json").open("x", encoding="utf-8",newline="\n") as f:
        json.dump(record,f,sort_keys=True,allow_nan=False,indent=2)
        f.write("\n")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("optics","annual","crosswalk","v1","v2","fields536","fields540","budget","output"):
        ap.add_argument("--"+name,type=Path,required=True)
    run(ap.parse_args())
