from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paper1_figure_tools import *

D="FigS6_european_JJA_context"
NAMES=["historical_mpi_members.csv","historical_mpi_paired_summary.csv","proxy_530_550.csv"]
def draw(f,opt,report):
    ms,ss,proxy=[S.records(opt.data/D/n) for n in NAMES]
    check(len(ms)==20 and len(ss)==2 and len(proxy)==42,"Counts")
    a=axis(f,12.5,16,26,49,"a")
    second=axis(f,47.5,16,26,49,"alps")
    b=axis(f,91.5,16,89,49,"b")
    for ax,x,label in [(a,1.4,"a"),(b,79.8,"b")]:
        letter(ax,x,3.6,label)
    text(f,12.5,3.6,"MPI-ESM",6.6,"bold")
    text(f,26,3.6,"10 paired members, 526–535 CE reference",6.1,color=gray)
    for i,(ax,region) in enumerate(zip([a,second],["Europe valid wheat grid","Alps 45-50N 10-15E"])):
        m=[v for v in ms if v["region"]==region]
        summary=choice(ss,region=region)
        check(len(m)==int(summary["n_members"])==len({r["member"] for r in m})==10,"Pair count")
        y=np.array([[float(r[f"anomaly_{ev}_degC"]) for ev in events] for r in m])
        delta=np.array([float(r["paired_anomaly_540_minus_536_degC"]) for r in m])
        check(np.allclose(y[:,1]-y[:,0],delta,atol=1e-9) and (delta>0).sum()==int(summary["count_positive"]),"Pairing")
        check(y.min()>-4 and y.max()<0,"Axis bounds")
        report[region]=dict(as_supplied=summary,bounds=[y.min(),y.max()],members=[v["member"] for v in m])
        for pair in y:
            ax.plot([0,1],pair,lw=.58,color="#8C9BA2",zorder=1)
        for j,ev in enumerate(events):
            ax.scatter(np.repeat(j,10),y[:,j],marker=M[ev],s=9.1,lw=.36,edgecolor="white",facecolor=CO[ev],zorder=2)
        ax.set(xlim=(-.24,1.24),ylim=(-4,0),yticks=[-4,-3,-2,-1,0])
        ax.set_xticks([0,1],["536","540"])
        ax.set_xlabel("Year (CE)")
        if not i:ax.set_ylabel("JJA temperature anomaly (°C)")
        centered(f,[25.5,60.5][i],10.4,["European wheat grid","Alps box"][i],6.4,True)
    text(f,91.5,3.6,"Tree-ring reconstructions",6.55,"bold")
    text(f,124,3.6,"Scaled over 1900–2003",6.15,color=gray)
    for year in (536,540):
        b.axvline(year,ls=(0,(3,2)),lw=.58,color=gray,zorder=1)
    b.axhline(0,color=light,lw=.46,zorder=.4)
    b.set(xlim=(530,550),ylim=(-6.5,1),xticks=np.arange(530,551,2),yticks=[-6,-5,-4,-3,-2,-1,0,1],
          xlabel="Year (CE)",ylabel="JJA temperature anomaly (°C)")
    for j,(site,co,ls) in enumerate(zip(["Alps","Altai"],["#313C43","#387D76"],["-",(0,(3.5,1.7))])):
        sub=sorted([v for v in proxy if v["site"]==site],key=lambda v:int(v["year"]))
        t=np.array([int(v["year"]) for v in sub])
        mask=np.array([v["event_year"]=="True" for v in sub])
        kind,={v["uncertainty_type"] for v in sub}
        cal,={v["calibration_as_recorded"] for v in sub}
        check(np.array_equal(t,np.arange(530,551)) and list(t[mask])==[536,540] and cal=="scaled 1900-2003","Proxy chronology")
        check(kind.endswith(["HALF_RMSE_EXTERNAL_REFERENCE","HALF_RMSE_OWN_SERIES_BOOTSTRAP"][j]),"Proxy uncertainty")
        lo,z,hi=[np.array([float(v[k]) for v in sub]) for k in ["reported_lower_degC","anomaly_degC","reported_upper_degC"]]
        check(np.all(lo<=z) and np.all(z<=hi) and -6.5<lo.min() and hi.max()<1,"Reported range")
        report[site]=dict(uncertainty=kind,scale=cal,reference="UNRESOLVED",event_years=t[mask],anomaly=z[mask],
                          bounds=[lo.min(),hi.max()])
        b.fill_between(t,lo,hi,fc=co,alpha=[.15,.2][j],lw=0,zorder=1.3)
        b.plot(t,z,color=co,ls=ls,lw=.87,zorder=3)
        for q,ev in enumerate(events):
            b.plot(int(ev),z[mask][q],marker=M[ev],ms=4.5,color=CO[ev],mec="white",mew=.5,ls="none",zorder=4)
        x=91.5+45*j
        key(f,x,10.4,6,co,.88,ls)
        text(f,x+7.4,10.4,site,6.35,"bold")
        text(f,x+15,10.4,["½ RMSE, external","½ RMSE, bootstrap"][j],6.03,color=gray)
    return dict(axes=[a,second,b],letters="ab",rows=[["a","alps"]])
