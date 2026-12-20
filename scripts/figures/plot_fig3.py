from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paper1_figure_tools import *

DIR="Fig3_aerosol_optics"
NAMES=tuple([f"fig3ab_saod550_lat_time_{ev}.csv" for ev in events]+
    [f"saod550_regional_series_{s}_corrected.csv" for s in scens]+
    [f"fig3d_extinction550_lat_alt_{ev}_peak_month{m}.csv" for ev,m in zip(events,[9,10])]+
    ["fig3_extinction_weighted_layer_altitude.csv"])

def curve(ax,x,y,ev):
    ax.plot(x,y,color=CO[ev],marker=M[ev],lw=1,ls=LS[ev],ms=2.55,mew=.4,markevery=[6,12,18,24,30],zorder=5)

def annotate(ax,coords):
    curves=ax.collections[-1]
    for val,pt in coords:
        check(val in curves.levels,"No such isoline")
        paths=curves.allsegs[list(curves.levels).index(val)]
        p=np.vstack(paths)
        scale=np.array([np.ptp(ax.get_xlim()),np.ptp(ax.get_ylim())])
        idx=np.argmin(np.linalg.norm((p-pt)/scale,axis=1))
        x,y=p[idx]
        labels=ax.clabel(curves,levels=[val],manual=[(x,y)],fmt="%g",fontsize=5.95,inline=True,
                         inline_spacing=12,colors=["white" if val<.53*ax.collections[0].levels[-1] else "#101719"])
        check(labels[-1].get_text()==f"{val:g}","Isoline mismatch")
        labels[-1].set_fontweight("bold")

def draw(f,opt,report):
    d=opt.data/DIR
    pos=[12,94]
    top=[8,51,94]
    axes=[axis(f,pos[i%2],top[i//2],65,30,k) for i,k in enumerate("abcdef")]
    for i,ax in enumerate(axes):
        letter(ax,pos[i%2]-10.8,top[i//2]-4.4,"abcdef"[i])
    for j,ev in enumerate(events):
        ax=axes[j]
        eventkey(f,pos[j],3.6,ev)
        text(f,pos[j]+17,3.6,"Draw 125, archived months",6.2,color=gray)
        x,y,z=grid(d/NAMES[j])
        check(z.shape==(36,37) and np.isclose(z.max(),[.6855,.4119][j],atol=.00005),"SAOD peak")
        sa=field(ax,x,y,z,np.arange(15)*.05,[.1,.3,.5])
        sa.set_rasterized(True)
        latitude(ax)
        months(ax)
        ax.set_xlabel("")
        ax.axhline(30,lw=.55,color="white",ls=(0,(4,3)))
        annotate(ax,([(.1,(27,45)),(.3,(20,58)),(.5,(11,48))],
                     [(.1,(5,-60)),(.3,(21,59))])[j])
        report[ev]=dict(saod_max=z.max(),latitude_support=[y[0],y[-1]],member=125)
        ax=axes[j+4]
        eventkey(f,pos[j],89.6,ev)
        text(f,pos[j]+17,89.6,"Draw 125, month "+str(j+9),6.2,color=gray)
        x,y,z=grid(d/NAMES[4+j],True)
        check(z.shape==(70,36) and np.isclose(z.max(),[.0584,.0369][j],atol=.00005),"Extinction")
        outside=(y<8)|(y>35)
        report[ev].update(extinction_max=z.max(),full_km=[y.min(),y.max()],visible_km=[8,35],
                 outside_nonzero=int(np.count_nonzero(z[outside])),
                 below8_max=z[y<8].max(),above35_max=z[y>35].max(),in_window_max=z[~outside].max())
        ext=field(ax,x,y,z,np.arange(13)*.005,[.01,.03,.05])
        ext.set_rasterized(True)
        latitude(ax,"x")
        ax.set(ylim=(8,35),yticks=[8,15,20,25,30,35],ylabel="Altitude (km)")
        annotate(ax,([(.01,(8,21)),(.03,(51,21)),(.05,(70,13))],
                     [(.01,(-49,19)),(.03,(4,24))])[j])
    bar(f,164,8,3.4,30,sa,np.arange(8)/10,"SAOD at 550 nm",".1f")
    bar(f,164,94,3.4,30,ext,np.arange(7)/100,"550 nm extinction (1/km)",".2f")
    for j,(reg,ylim) in enumerate(zip(["NHET","GLOBAL"],[.65,.35])):
        ax=axes[2+j]
        text(f,pos[j],46.6,["30–90°N","Global"][j],6.6,"bold")
        text(f,pos[j]+15,46.6,"Weighted median and 5–95% interval",6.2,color=gray)
        for i,ev in enumerate(events):
            r=[v for v in S.records(d/NAMES[i+2]) if v["region"]==reg]
            t=np.array([float(v["month_node"]) for v in r])
            check(np.array_equal(t,np.arange(37)),"Node order")
            lo,med,hi=np.array([triple(v) for v in r]).T
            check(lo.min()>=0 and hi.max()<=ylim,"SAOD intervals")
            ax.fill_between(t,lo,hi,color=tint(CO[ev],.34),lw=0)
            curve(ax,t,med,ev)
            report[ev][reg]=dict(median_peak=med.max(),min_q05=lo.min(),max_q95=hi.max())
        months(ax)
        ax.set(ylabel="SAOD at 550 nm",ylim=(0,ylim),yticks=np.arange(0,ylim,.1))
        fmt_decimal(ax)
        ax.set_xlabel("Archived month")
    for i,ev in enumerate(events):
        eventkey(f,162,55+6*i,ev,line=True)
    hax=axis(f,94,134,65,10.5,"weighted_height")
    text(f,12,135,"Global extinction-weighted altitude (km)",6.5,"bold")
    for j,ev in enumerate(events):
        vals=[v for v in S.records(d/NAMES[-1]) if v["event"]==ev]
        t=np.array([float(r["month_node"]) for r in vals])
        h=np.array([float(r["global_extinction_weighted_altitude_km"]) for r in vals])
        check(np.array_equal(t,np.arange(37)) and h.min()>=15 and h.max()<=24,"Height")
        curve(hax,t,h,ev)
        eventkey(f,12+j*27,141.8,ev,line=True)
        report[ev]["weighted_km"]=[h.min(),h.max()]
    months(hax)
    hax.set(ylim=(15,24),yticks=[15,18,21,24],xlabel="")
    text(f,163,144.3,"Month",6.1)
    return dict(axes=axes,letters="abcdef",rows=[list(s) for s in ("ab","cd","ef")],cols=[list(s) for s in ("ace","bdf")])
