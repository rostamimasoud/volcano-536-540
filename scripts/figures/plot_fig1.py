from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paper1_figure_tools import *

import shapefile
import cartopy.crs as crs
from matplotlib.collections import PolyCollection
DIR="Fig1_evidence_design"
NAMES=("Figure1_V3_Core_Site_Registry.csv","isotope_overworld_fractions.csv","tephra_and_multiple_source_notes.csv")
def base(ax,north,cache,report):
    # Only pre-existing local boundaries. Never invoke Cartopy's downloader.
    geo=crs.PlateCarree()
    target=crs.NorthPolarStereo(central_longitude=-42) if north else crs.SouthPolarStereo()
    half,cy=(1800,-1925) if north else (3400,0)
    ax.set(xlim=(-half,half),ylim=(cy-half,cy+half),xticks=[],yticks=[])
    ax.set_aspect("equal")
    ax.set_facecolor("#E7EFF3")
    for s in ax.spines.values():
        s.set_visible(True)
        s.set(lw=.4,edgecolor="#9EAFB8")
    def project(lo,la):
        return target.transform_points(geo,np.asarray(lo),np.asarray(la))[:,:2]/1000
    polys=[]
    paths={k:cache/("ne_50m_land."+k) for k in ("shp","shx","dbf")}
    dig={p.name:S.sha(p) for p in paths.values()}
    with shapefile.Reader(**{k:str(v) for k,v in paths.items()}) as sf:
        for p in sf.iterShapes():
            if (north and p.bbox[3]<51) or (not north and p.bbox[1]>-45): continue
            v=np.asarray(p.points)
            for piece in np.split(v,list(p.parts)[1:]):
                if (north and np.max(piece[:,1])<51) or (not north and np.min(piece[:,1])>-45): continue
                ring=project(*piece.T)
                if np.all(np.isfinite(ring)):
                    polys.append(ring)
    check(dig=={p.name:S.sha(p) for p in paths.values()} and len(polys)>0,"Boundary inputs")
    report["Natural_Earth_local_land_50m"]=dig
    ax.add_collection(PolyCollection(polys,facecolors="#FFFDF7",edgecolors="#899CA6",lw=.32,zorder=1))
    for lon in range(0,360,30):
        lat=np.linspace(40,90,61)*(1 if north else -1)
        ax.plot(*project(lat*0+lon,lat).T,color="#BCCBD1",lw=.25,zorder=1.1)
    for lat in [60,70,80]:
        lon=np.arange(-180,181)
        ax.plot(*project(lon,(1 if north else -1)*lat+lon*0).T,color="#BCCBD1",lw=.25,zorder=1.1)
    ax.set_rasterization_zorder(1.4)
    return target

def draw(f,opt,report):
    sites,iso,ash=[S.records(opt.data/DIR/n) for n in NAMES]
    regions=["Greenland","Antarctica"]
    r=[v for v in iso if v["Event"]=="536" and v["MainFigure_Eligible"]=="YES"]
    check(len(sites)==8 and len(r)==2 and len(ash)==2,"Filtering")
    check("Aleutian" in choice(ash,Event="536")["Value_or_Statement"] and "No tephra" in choice(ash,Event="540")["Value_or_Statement"],"Evidence")
    check("tropical" in choice(iso,Event="540")["Quantity"],"540 pattern")
    loc={"NEEM":(-115,-941),"NGRIP":(755,-1270),"GRIP":(865,-2110),"Dye 3":(-690,-2750),
         "DML05":(870,2440),"DML07":(-1020,2010),"Law Dome":(2260,-2180),"WAIS Divide":(-1740,-1550)}
    maps=[]
    count=[]
    for i,region in enumerate(regions):
        x=[3,62.5][i]
        ax=axis(f,x,8.5,56,56,"a" if i==0 else "south")
        maps.append(ax)
        if i==0: letter(ax,1.4,4,"a")
        text(f,x+6 if not i else x,4,region,6.8,"bold")
        proj=base(ax,i==0,opt.map_cache,report)
        sub=[v for v in sites if v["region"]==region]
        count.append([sum(v["event_"+ev]!="N/A" for v in sub) for ev in events])
        for v in sub:
            name=v["site"]
            xx,yy=proj.transform_point(float(v["lon"]),float(v["lat"]),crs.PlateCarree())
            xx,yy=xx/1000,yy/1000
            both=v["event_536"]!="N/A"
            check(v["event_540"]!="N/A" and both==(not i or name=="WAIS Divide"),"Site membership")
            u,w=loc[name]
            if name=="NEEM":
                hx,xx2,yy2="center",u,w-100
            elif name in ("Law Dome","WAIS Divide"):
                hx="center"
                xx2,yy2=u,w+230
            else:
                hx="left" if u>0 else "right"
                xx2,yy2=u-(1 if u>0 else -1)*(68 if not i else 125),w
            ax.plot([xx,xx2],[yy,yy2],color=gray,lw=.52,zorder=3)
            ms=2.0 if name.startswith("DML") else 3.95
            ax.plot(xx,yy,marker="^" if i else "o",mec=ink,mfc=ink if both else "white",ms=ms,mew=.64,ls="none",zorder=5)
            note(ax,u,w,name,6.3,ha=hx,b=True)
    report["regional_counts"]=count
    check(count==[[4,4],[1,4]],"Coverage")
    text(f,123,4,"b",8,"bold")
    for j,ev in enumerate(events):
        cx=151.5+20*j
        centered(f,cx,13,ev+" CE",6.6,True,color=deep[ev])
        for i in range(2):
            cy=23+i*12
            n=count[i][j]
            if not j:text(f,123,cy,regions[i],6.3)
            for k in range(n):
                symbol(f,cx-6.6+k*2.55,cy,["o","^"][i],CO[ev],ms=3.8,edge=.5)
            centered(f,cx+6.1,cy,str(n),6.8,True)
    for y in (17,29,41):span(f,123,y,57.5)
    text(f,123,13,"Core count",6.3,"bold")
    text(f,123,47.5,"Event-integrated deposition",6.3,"bold")
    for idx,s in enumerate(["536 and 540 CE","540 CE only"]):
        for x,m in [(124.2,"o"),(128.1,"^")]:
            symbol(f,x,53.3+idx*5.7,m,ink,"white" if idx else ink)
        text(f,131.8,53.3+idx*5.7,s,6.3)
    ax=axis(f,14,76.3,43.5,26.8,"c")
    letter(ax,1.4,70,"c")
    eventkey(f,14,70,"536")
    text(f,31,70,"Deposited sulfate (±1σ)",6.15,color=gray)
    cores=["Tunu2013","NEEM-2011-S1"]
    ax.set(xlim=(-.5,1.5),ylim=(0,1),yticks=[0,.25,.5,.75,1],ylabel="Overworld fraction")
    fmt_decimal(ax)
    ax.set_xticks([0,1],cores)
    ax.tick_params(axis="x",length=0,pad=4)
    for j,core in enumerate(cores):
        entry,=[v for v in r if core in v["Quantity"]]
        mid,err=float(entry["Value"]),float(entry["Uncertainty"])
        check(mid==[.59,.50][j] and err==.08,"Isotope values")
        report[core]=dict(fraction=mid,one_sigma=err)
        points(ax,j,[mid-err,mid,mid+err],"536",ms=3.8,caps=2.5)
        note(ax,j,mid+.215,f"{mid:.2f} ± {err:.2f}",b=True)
    text(f,63,70,"d",8,"bold")
    for x,t in [(71,"Event"),(91,"Source evidence"),(151,"Model branch")]:
        text(f,x,70,t,6.45,"bold")
    for j,ev in enumerate(events):
        y=82.5+16.5*j
        span(f,68,y-8.3,112.5)
        eventkey(f,71,y,ev)
        lines=[("Tephra affinities with multiple regions","in western North America."),
               ("No associated polar tephra identified.","Tropical-type sulfur isotope pattern.")][j]
        for k,s in enumerate(lines):
            text(f,91,y-2.2+4.4*k,s,6.3)
        f.add_artist(Rectangle((149/183,1-(y+5.65)/110),31.5/183,11.3/110,transform=f.transFigure,
                    facecolor=tint(CO[ev],.095),lw=0,zorder=0))
        text(f,151,y-2.15,["TF2","TF1"][j],6.5,"bold",color=deep[ev])
        text(f,151,y+2.1,["N. extratropical","Tropical"][j],6.15)
    report["map_detail"]="DML05 and DML07 use smaller markers at projected positions"
    return dict(axes=maps,letters="abcd",rows=[["a","south"]])
