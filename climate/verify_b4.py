"""Standard-library regression checks for compact B4 results. No server files required."""
import csv
from itertools import product
import json
from math import isfinite
from pathlib import Path
import sys

REF = Path(__file__).resolve().parent / "reference" / "b4"
YEARS = ("536","540")
VERSIONS = ("V1","V2")
DOMAINS = ("GLOBAL","NHET","SHET","TROP")
SEASONS = ("ANNUAL","JJA")
MONTHS = tuple(f"M{i:02d}" for i in range(1,13))
DAYS = (31,29,31,30,31,30,31,31,30,31,30,31)


def check(ok,label):
    if not ok:
        raise ValueError(label)


def near(x,y,tolerance=1e-10):
    check(abs(x-y)<tolerance,"residual exceeded tolerance")


def table(root,name,fields,keys):
    with (root/name).open(encoding="utf-8",newline="") as f:
        rows = list(csv.DictReader(f))
    data = {tuple(row[k] for k in fields.split()):row for row in rows}
    check(len(rows)==len(data) and set(data)==set(keys),name+" coverage")
    return data


def verify(root):
    record = json.loads((root/"diagnostics.json").read_text(encoding="utf-8"))
    check(record["production_ready"] is False and record["runtime_tested"] is False,"scope")
    check([record["tables"][v]["wavelengths"] for v in VERSIONS]==[29,298],"table versions")
    for year in YEARS:
        e = record["events"][year]
        check(e["sw_column_error"]<1e-12,"column SW")
        for v in VERSIONS:
            check(e[v]["max_angle32_vs64_Wm2"]<.002 and e[v]["max_cell_quadrature_error"]<1e-11,
                  "quadrature")
    paths = [(f"{v}/{y}_H30/strat_aerosol_{k}_{int(y)+offset}.nc",)
             for v,y,k,offset in product(VERSIONS,YEARS,("sw","ir"),(-1,0,1))]
    files = table(root,"bundle_manifest.csv","file",paths)
    for key,row in files.items():
        check(int(row["bytes"])>0 and len(row["sha256"])==64 and int(row["sha256"],16)>0,"hash")
    coords = [(y,v,k,p) for y,p in product(YEARS,("101325","70000","45000","32000"))
              for v,k in (("shared","SW"),("V1","LW"),("V2","LW"))]
    geo = table(root,"native_placement.csv","event thermal spectrum surface_Pa",coords)
    for (_,_,k,p),row in geo.items():
        check(int(row["columns"])==(14 if k=="SW" else 16)*96*24,"coverage")
        check(0<=float(row["max_abs_moment_error"])<1e-12,"conservation")
        lost = float(row["max_below_ground_pct"])
        check((0<=lost<1e-9 if p!="32000" else 0<lost<100),"surface clipping")
        check(0<float(row["min_above250_midpoint_pct"])<=float(row["max_above250_midpoint_pct"])
              <=100+1e-10,"vertical support")
    with (root/"profile.csv").open(encoding="utf-8",newline="") as f:
        prof = list(csv.DictReader(f))
    check(len(prof)==48 and float(prof[0]["pressure_hPa"])==0,"pressure profile")
    for key in prof[0]:
        values = [float(r[key]) for r in prof]
        check(all(x<=y+1.e-11 for x,y in zip(values,values[1:])),"cumulative profile")
        near(values[-1],1013.25 if key=="pressure_hPa" else 100.)
    for row in prof:
        near(float(row["low_536_pct"]),float(row["low_540_pct"]))
    bands = table(root,"thermal_bands.csv","event band",product(YEARS,map(str,range(1,17))))
    for row in bands.values():
        x,y = [float(row[v+"_reference_abs"]) for v in VERSIONS]
        check(x>0 and y>0 and float(row["archived_input_abs"])>0,"absorption")
        near(100*(y/x-1),float(row["V2_minus_V1_pct"]))
    fixed = table(root,"fixed_profile_lw.csv","event thermal period region",
                  product(YEARS,VERSIONS,SEASONS,DOMAINS))
    alt = table(root,"thermal_check.csv","event thermal weight_K region",
                product(YEARS,VERSIONS,("215.0","250.0","288.15"),DOMAINS))
    for row in fixed.values():
        check(row["status"]=="FIXED_PROFILE_LW_ONLY","experiment scope")
        near(float(row["native_Wm2"])-float(row["low_Wm2"]),float(row["placement_difference_Wm2"]))
    for (y,v,t,r),row in alt.items():
        near(float(row["native_E3_Wm2"])-float(row["low_E3_Wm2"]),float(row["delta_E3_Wm2"]))
        check(0<float(row["missing_LW_blackbody_pct"])<float(row["missing_first_band_blackbody_pct"])<100,
              "spectral range")
        if t=="250.0":
            check(float(row["max_angle32_error_Wm2"])<2e-4,"angular error")
            for p in ("native","low"):
                near(float(fixed[y,v,"ANNUAL",r][p+"_Wm2"]),float(row[p+"_E3_Wm2"]),2e-4)
        else:
            check(row["max_angle32_error_Wm2"]=="","uncomputed angular case")
    for v,t in product(VERSIONS,("215.0","250.0","288.15")):
        for r,sign in (("GLOBAL",1),("NHET",-1)):
            a,b = [float(alt[y,v,t,r]["native_E3_Wm2"]) for y in YEARS]
            check((b-a)*sign>0,"change in case ranking, investigate")
    history = table(root,"archived_budget.csv","period net_down",
                    product(MONTHS+SEASONS,("SW","LW","NET")))
    for (period,var),row in history.items():
        check(row["status"]=="ARCHIVED_PLACEMENT_FAILED","archived result label")
        near(float(row["d540_Wm2"])-float(row["d536_Wm2"]),float(row["dd_Wm2"]))
        near(sum(float(row[k+"_contrib"]) for k in ("NHET","tropics","SHET")),float(row["dd_Wm2"]))
        for k in list(row)[3:]:
            x = float(row[k])
            check(isfinite(x),"nonfinite budget")
            if var=="NET":
                near(sum(float(history[period,s][k]) for s in ("SW","LW")),x)
            if period in SEASONS:
                ix = range(12) if period=="ANNUAL" else range(5,8)
                near(sum(DAYS[i]*float(history[MONTHS[i],var][k]) for i in ix)
                     /sum(DAYS[i] for i in ix),x)
    print("B4 verified 24 candidate records, 24 placements, 32 bands, 80 LW and 42 historical budgets.")


if __name__=="__main__":
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else REF)
