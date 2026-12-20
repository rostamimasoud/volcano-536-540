"""Write and verify isolated 70-cell test bundles. Requires the new reader."""
import json
import netCDF4 as nc
import numpy as np
from audit import REF, read_fields, rows
from budget import LAT, sha
from optics import l47_edges, moments, overlap, reference_pa, transfer
from vertical import column, require

DIGEST = json.loads((REF/"input_sha256.json").read_text())
P = reference_pa(np.arange(4.75, 40., .5))[::-1]
SCHEMA = "B4_NATIVE70_MOMENTS_TEST_ONLY"


def inputs(optics, case, grid):
    name = case + "_optical_state.npz"
    path = optics/name
    require(sha(path) == DIGEST["optics/"+name] and
            sha(grid) == DIGEST["grid/"+grid.name], "changed optical source")
    with np.load(path, allow_pickle=False) as f:
        z = {k:f[k] for k in ("ext","ssa","asy","wl","alt","time_month","lat","reff")}
    np.testing.assert_array_equal(z["alt"], np.arange(5.,40.,.5))
    np.testing.assert_array_equal(z["wl"], [.38,.44,.525,.55,.67,.87,1.02])
    np.testing.assert_array_equal(z["time_month"], np.arange(.5,37.,1.))
    index = sorted(rows(grid), key=lambda r:int(r["Target_Lat_Index"]))
    lat = np.array([int(r["Source_Lat_Index"]) for r in index])
    np.testing.assert_array_equal(lat, np.abs(z["lat"][None, :] - LAT[:, None]).argmin(axis=1))
    # Preserve the historical SW wavelength choices to isolate the thermal comparison.
    bands = [6]*8 + [4,2,0,0,0,6]
    solar = [z[name][:24].transpose(2,3,1,0)[::-1, bands][:,:,lat,:]
             for name in ("ext","ssa","asy")]
    solar[0] *= .5
    return lat, z["reff"][:24].T[::-1], .5*z["ext"][:24,:,:,2].T[::-1], solar


def archived(annual, event, kind):
    name = f"annual/{event}_H30/strat_aerosol_{kind}_{event}.nc"
    p = annual / name.split("/",1)[1]
    require(sha(p) == DIGEST[name], "unexpected archived event input")
    with nc.Dataset("input",memory=p.read_bytes()) as ds:
        return read_fields(ds,kind,12)


def solar_check(annual, event, solar):
    prior = archived(annual,event,"sw")
    err = np.max(np.abs(solar[0][..., :12].sum(axis=0)-prior["aod"]))
    require(err < 1e-12, "SW column discontinuity")
    return float(err)


def package(root, case, version, kind, fields, lut_hash):
    """Calendar convention: zeros in previous year, then month centres 0..23."""
    event = int(case[:3])
    year_dir = root / version / f"{event}_H30"
    year_dir.mkdir(exist_ok=True, parents=True)
    names = ("ext","ssa","asy") if kind=="sw" else ("ext","ssa")
    bands = 14 if kind=="sw" else 16
    require(len(names)==len(fields) and all(x.shape == (70,bands,96,24) for x in fields),
            "unexpected fields")
    manifests = []
    for offset in (-1,0,1):
        year = event + offset
        dest = year_dir/f"strat_aerosol_{kind}_{year}.nc"
        payload = {}
        for k,x in zip(names,fields):
            payload[k] = (np.zeros((bands,70,96,12)) if offset<0
                          else x.swapaxes(0,1)[...,offset*12:(offset+1)*12])
        payload["aod"] = payload["ext"].sum(axis=1)
        payload.update(lat=LAT, p_lim=P, time=np.arange(1.,13.))
        d = nc.Dataset("memory.nc", "w", format="NETCDF3_64BIT_OFFSET", memory=8192+sum(a.nbytes for a in payload.values()))
        try:
            for name,size in dict(nwl=bands,mlev=70,ilev=71,lat=96,time=12).items():
                d.createDimension(name,size)
            d.setncatts(dict(schema=SCHEMA,case_id=case,thermal_branch=version,
                             year_CE=year, event_year_CE=event, NOT_FINAL_PRODUCTION_FORCING="true",
                             optics_sha256=DIGEST["optics/"+case+"_optical_state.npz"],
                             thermal_lut_sha256=lut_hash,
                             time_convention="1..12 calendar month slots, one-based",
                             ext_definition="dimensionless cell-integrated extinction optical depth",
                             mapping="Pa top to bottom, native altitude centre +/-250 m",
                             SW="archived V1 nearest-wavelength sampling retained"))
            axes = dict(aod=("nwl","lat","time"),lat=("lat",),p_lim=("ilev",),time=("time",))
            for name,arr in payload.items():
                v = d.createVariable(name, "f8", axes.get(name, ("nwl","mlev","lat","time")))
                v.units = dict(lat="degrees_north", p_lim="Pa",time="1").get(name,"1")
                v[:] = np.ascontiguousarray(arr)
        finally:
            data = d.close()
        with dest.open("xb") as f:
            f.write(data)
        with nc.Dataset("verify.nc",memory=dest.read_bytes()) as ds:
            require(ds.schema==SCHEMA and ds.year_CE==year and ds.thermal_branch==version
                    and ds.case_id==case and ds.thermal_lut_sha256==lut_hash, "metadata")
            for name,arr in payload.items():
                np.testing.assert_array_equal(ds[name][:], arr)
        manifests.append(dict(file=dest.relative_to(root).as_posix(), sha256=sha(dest),
                              bytes=dest.stat().st_size))
    return manifests


def independent_overlap(src, dst):
    """Integrate source cumulative basis functions, independent of pairwise intersection."""
    x = np.log(src)
    at = np.log(np.maximum(dst,src[0]))
    cumulative = np.clip((at[:,None]-x[None,:-1])/np.diff(x),0.,1.)
    return np.diff(cumulative,axis=0)


def placement(event, branch, kind, fields):
    """Assess all 24 months, all bands and latitude rows. Columns are independent."""
    result = []
    for ps in (101325,70000,45000,32000):
        dst = l47_edges(ps)
        w = overlap(P, dst)
        independent = independent_overlap(P, dst)
        np.testing.assert_allclose(w, independent, atol=4e-14, rtol=0)
        # The final stress column may end inside an active source bin.
        retained = independent.sum(axis=0)
        worst = 0.
        for key,x in moments(*fields).items():
            actual = transfer(w,x)
            target = (x*retained[:,None,None,None]).sum(axis=0)
            err = float(np.max(abs(actual.sum(axis=0)-target)))
            worst = max(worst,err)
            if key=="extinction":
                total = x.sum(axis=0)
                loss = np.max((total-target)/total)
                above = actual[column(ps)[0]<25000].sum(axis=0)
                nonzero = target>0
                frac = above[nonzero]/target[nonzero]
                require(nonzero.all() and (frac>0).all(), "lost aerosol or no material aloft")
                if ps != 32000:
                    require(loss<1.e-12, "unexpected truncation")
        require(worst<1.e-12, "column moment error")
        result.append(dict(event=event, thermal=branch, spectrum=kind, surface_Pa=ps,
                           columns=int(total.size), max_abs_moment_error=worst,
                           max_below_ground_pct=100*max(0.,float(loss)),
                           min_above250_midpoint_pct=100*float(frac.min()),
                           max_above250_midpoint_pct=100*float(frac.max())))
    return result
