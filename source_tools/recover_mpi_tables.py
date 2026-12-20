"""Recover the two small Fig. S6 statistical tables from a supplied historical workbook.
Does not open the original climate fields or recalculate their anomalies.
"""
from pathlib import Path
import argparse, csv, hashlib, io, json, math
from openpyxl import load_workbook
import numpy as np

def require(v, why):
    if not v:raise ValueError(why)

def encode(table):
    buf=io.StringIO(newline="")
    csv.writer(buf,lineterminator="\r\n").writerows(table)
    return buf.getvalue().encode("utf-8-sig")

def recover(book):
    wb=load_workbook(book,read_only=True,data_only=True,keep_links=False)
    try:
        rows=wb["Event_DeltaT"].iter_rows(values_only=True)
        require(tuple(next(rows))==("Member","Event","Region","Season","DeltaT_median_degC"),"Unrecognised workbook")
        groups={}
        for member,event,region,season,value in rows:
            key=(member,event,region)
            require(season=="JJA" and key not in groups and math.isfinite(float(value)), "Unexpected record")
            groups[key]=float(value)
        meta=wb["MPI_Metadata"].iter_rows(values_only=True)
        header=next(meta)
        file_index=[dict(zip(header,row)) for row in meta]
    finally:wb.close()
    members=sorted(r["Member"] for r in file_index)
    require(members==[f"evd{i:04d}" for i in range(1,11)],"Ten archive IDs required")
    regions=("Europe valid wheat grid","Alps 45-50N 10-15E")
    require(set(groups)=={(m,e,r) for m in members for e in (536,540) for r in regions},"Incomplete pairs")
    pairs=[["region","member","anomaly_536_degC","anomaly_540_degC","paired_anomaly_540_minus_536_degC"]]
    summary=[["region","n_members","paired_540_minus_536_median_degC","p10_degC","p90_degC","count_positive"]]
    for r in regions:
        d=[]
        for m in members:
            a,b=[groups[m,y,r] for y in (536,540)]
            pairs.append([r,m,a,b,b-a])
            d.append(b-a)
        lo,med,hi=map(float,np.percentile(d,[10,50,90],method="linear"))
        summary.append([r,len(members),med,lo,hi,sum(value>0 for value in d)])
    return {"P37":encode(pairs),"P38":encode(summary)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("historical_workbook",type=Path)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args()
    manifest=json.loads(Path(__file__).with_name("mpi_targets.json").read_text(encoding="utf8"))
    require(not a.output.exists(),"Choose an unused output folder")
    out=recover(a.historical_workbook)
    for k,b in out.items():require(hashlib.sha256(b).hexdigest()==manifest[k]['sha256'],"Historical check failed for "+k)
    a.output.mkdir(parents=True,exist_ok=False)
    for k,b in out.items():
        with (a.output/manifest[k]["file"]).open("xb") as f:f.write(b)
    print("Verified P37 and P38 from the supplied workbook. Source netCDF files were not checked.")
if __name__=='__main__':main()

