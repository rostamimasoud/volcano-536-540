"""Native-reader regression vectors with cumulative-integral reference answers."""
import argparse
import csv
from pathlib import Path
import sys
import netCDF4 as nc
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from audit import EVENTS
from budget import LAT, sha
from native import SCHEMA, P, independent_overlap, DIGEST
from optics import l47_edges, overlap
from vertical import column, require


def load(bundle, index, version, event, kind):
    """Verify all supplied data, then retain previous Dec, event Jan-Dec, next Jan."""
    values = []
    for offset, select in ((-1,slice(-1,None)),(0,slice(None)),(1,slice(0,1))):
        year = event + offset
        name = f"{version}/{event}_H30/strat_aerosol_{kind}_{year}.nc"
        path = bundle/"candidates"/name
        require(sha(path)==index.pop(name), "bundle fingerprint")
        with nc.Dataset("bundle",memory=path.read_bytes()) as d:
            require(d.schema == SCHEMA and d.thermal_branch == version and
                    d.year_CE == year and d.event_year_CE == event and d.case_id == EVENTS[event]
                    and d.optics_sha256 == DIGEST["optics/"+EVENTS[event]+"_optical_state.npz"],
                    "bad calendar or event")
            np.testing.assert_array_equal(d["time"][:],np.arange(1.,13.))
            np.testing.assert_allclose(d["lat"][:],LAT,rtol=0,atol=1e-10)
            np.testing.assert_allclose(d["p_lim"][:],P,rtol=0,atol=1e-7)
            names = ["ext","ssa"] + (["asy"] if kind=="sw" else [])
            data = []
            for k in names:
                z = d[k][:]
                require(d[k].dimensions==("nwl","mlev","lat","time") and
                        z.shape==(14 if kind=="sw" else 16,70,96,12) and
                        not np.ma.is_masked(z) and np.isfinite(z).all(), "axes or fill")
                require(offset!=-1 or not z.any(), "previous year")
                if k=="ext":
                    require((z>=0).all(), "negative optical depth")
                    np.testing.assert_allclose(z.sum(axis=1),d["aod"][:],rtol=0,atol=1e-12)
                elif k=="ssa":
                    require(((z>=0)&(z<=1)).all(), "albedo")
                else:
                    require((abs(z)<=1).all(), "asymmetry")
                data.append(np.asarray(z[...,select]).copy())
            values.append(data)
    return [np.concatenate(x,axis=-1) for x in zip(*values)]


def combine(background, addition):
    """Reference calculation for mixed moments. Input and output are bottom first."""
    e0,w0,g0,a0 = np.split(background,[14,28,42],axis=1)
    e,s,g,a = np.split(addition,[14,28,42],axis=1)
    scattering = e0*w0+s
    e1 = e0+e
    w1 = np.divide(scattering,e1,out=np.zeros_like(e),where=e1>0)
    g1 = np.divide(e0*w0*g0+g,scattering,out=np.zeros_like(g),where=scattering>0)
    return np.column_stack((e1,np.where(e>0,w1,w0),np.where(e>0,g1,g0),a0+a))


def expected(edges,ps,w,sw,ssa,asy,lw,lssa,bg):
    """Interpolate source moments first, then integrate using cumulative basis functions."""
    src = np.concatenate((sw,sw*ssa,sw*ssa*asy,lw*(1.-lssa)),axis=0)
    summed = np.einsum("bim,m->ib",src,w)
    target = l47_edges(ps)
    mat = independent_overlap(edges,target)
    answer = combine(bg,np.einsum("ki,ib->kb",mat,summed)[::-1])
    # Separate layer-first path, with pressure interfaces recovered from thickness.
    alternate = overlap(edges,np.r_[0.,np.cumsum(np.diff(target))])
    per_slot = np.einsum("ki,bim->kmb",alternate,src)
    direct = combine(bg,(w[0]*per_slot[:,0]+w[1]*per_slot[:,1])[::-1])
    np.testing.assert_allclose(direct,answer,atol=2e-12,rtol=0)
    return answer


def cases(bundle):
    with (bundle/"bundle_manifest.csv").open(encoding="utf-8") as f:
        records = list(csv.DictReader(f))
    index = {x["file"]:x["sha256"] for x in records}
    require(len(index)==len(records)==24,"expected two complete bundles")
    for event in EVENTS:
        for v in ("V1","V2"):
            inputs = load(bundle,index,v,event,"sw")+load(bundle,index,v,event,"ir")
            for t in range(13):
                for j,ps in enumerate((101325,70000,45000,32000)):
                    row = (17*t+29*j)%96
                    values = [x[:,:,row,t:t+2] for x in inputs]
                    weights = np.array(((1.,0.),(.5,.5),(.2,.8),(0.,1.))[j])
                    bg = np.zeros((47,58))
                    if j in (0,2):
                        bg[:,:14] = .006
                        bg[:,14:28] = .88
                        bg[:,28:42] = .65
                        bg[:,42:] = .01
                    result = expected(P,ps,weights,*values,bg)
                    if t==0 and j==0:
                        np.testing.assert_array_equal(bg,result)
                    yield (P,np.diff(l47_edges(ps)),column(ps)[0],weights,*values,bg,result)
    require(not index,"extra files")


def write(bundle,dest):
    require(not dest.exists() and not dest.resolve().is_relative_to((bundle/"candidates").resolve()),
            "pick a new vector file outside candidate folders")
    n = 0
    with dest.open("x",encoding="ascii",newline="\n") as f:
        f.write("208\n")
        for case in cases(bundle):
            for array in case:
                x = array.ravel(order="F")
                for i in range(0,len(x),8):
                    f.write(" ".join(format(v,".17g") for v in x[i:i+8])+"\n")
            n += 1
    require(n==208,"incomplete fixture set")
    print("Verified 24 files, 208 Python comparisons. Fortran vectors:",sha(dest))


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundle",type=Path)
    ap.add_argument("dest",type=Path)
    args=ap.parse_args()
    write(args.bundle,args.dest)
