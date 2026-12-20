from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from figure_tools import *

from plot_optical_fields import annotate
D="FigS4_size_and_persistence"
NAMES=["figS4a_reff_persistence_by_scenario.csv","figS4b_reff_lat_alt_536_month9.csv","figS4b_reff_lat_alt_540_month10.csv"]
def draw(f,opt,report):
    report["hash_plot_optical_fields"]=S.sha(HERE/"plot_optical_fields.py")
    d=opt.data/D
    r=S.records(d/NAMES[0])
    check(len(r)==30,"Expected 30 intervals")
    groups=[("536",46,30),("536",56,30),("536",56,100),("536",56,150),("540",15,30)]
    upper=[axis(f,x,10,46,29,k) for x,k in zip([13,74,135],["a","mean","duration"])]
    letter(upper[0],1.4,3.9,"a")
    eventkey(f,13,3.9,"536")
    eventkey(f,30,3.9,"540")
    for i,mo in enumerate(["January","July"]):
        symbol(f,55+i*18,3.9,"o",ink,"white" if i else None)
        text(f,57.5+i*18,3.9,mo,6.25)
    text(f,90,3.9,"Median and 5–95% interval",6.2,color=gray)
    text(f,135,3.9,"Latitude and pressure (hPa)",6.2,color=gray)
    for i,(ax,k,lab,limits) in enumerate(zip(upper,["peak_reff_um","mean_reff_3yr_um","persistence_e_folding_months"],
                      ["Peak radius (µm)","3-year mean radius (µm)","Persistence (months)"],[(.4,.76),(.28,.63),(11,21)])):
        ax.set_xlim(-.53,4.53)
        ax.set_ylim(*limits)
        ax.set_ylabel(lab)
        ax.set_yticks([[.4,.5,.6,.7],[.3,.4,.5,.6],[12,14,16,18,20]][i])
        ax.set_xticks(range(5),[f"{la}°N\n{p}" for ev,la,p in groups])
        ax.tick_params(axis="x",labelsize=5.8,length=0,pad=4)
        ax.axvline(3.5,lw=.48,color=light)
        report[k]={}
        for j,(ev,la,p) in enumerate(groups):
            for m,mo in enumerate(["JAN","JUL"]):
                sc=f"{ev}_C{la}_H{p}_{mo}"
                q=triple(choice(r,scenario_id=sc,metric=k))
                check(limits[0]<=q[0]<=q[2]<=limits[1],"Interval clipped")
                points(ax,j+[-.14,.14][m],q,ev,fill=not m,caps=1.6,ms=3.2)
                report[k][sc]=q
    lower=[]
    for i,ev in enumerate(events):
        left=[12,94][i]
        ax=axis(f,left,59,65,41,"bc"[i])
        lower.append(ax)
        letter(ax,left-10.7,54,"bc"[i])
        eventkey(f,left,54,ev)
        text(f,left+16.5,54,"Draw 125, month "+str(9+i),6.2,color=gray)
        x,y,z=grid(d/NAMES[i+1],True,True)
        n=int(np.isnan(z).sum())
        check(z.shape==(70,36) and n==458,"Missing cells")
        report[ev]=dict(masked=n,min_radius=np.nanmin(z),max_radius=np.nanmax(z),full_height_km=[y.min(),y.max()])
        cs=field(ax,x,y,z,np.linspace(.10,.85,16),[.25,.45,.65],"viridis",True)
        cs.set_rasterized(True)
        latitude(ax,"x")
        ax.set(ylabel="Altitude (km)",ylim=(5,39.5),yticks=[5,10,15,20,25,30,35])
        annotate(ax,[[ (.25,(-19,24)),(.45,(24,22)),(.65,(63,19)) ],
                     [ (.25,(50,27)),(.45,(-21,25)),(.65,(1,27)) ]][i])
    bar(f,164,59,3.4,41,cs,[.10,.25,.40,.55,.70,.85],"Effective radius (µm)",".2f")
    return dict(axes=upper+lower,letters="abc",rows=[["a","mean","duration"],["b","c"]])
