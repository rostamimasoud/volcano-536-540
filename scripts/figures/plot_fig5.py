from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paper1_figure_tools import *

DIR="Fig5_injection_pressure"
NAMES=("fig5ab_pressure_summary_corrected.csv","fig5c_event_ratios.csv")
levels=np.array([30,100,150])
months_used=["JAN","JUL"]
variables=["eta_NHET","I_NHET_AODmonth"]
def draw(f,opt,report):
    table,source=[S.records(opt.data/DIR/n) for n in NAMES]
    ratios=[r for r in source if r["draw_weights"]=="corrected" and "C56" in r["scenario_536"] and r["metric"] in variables]
    check(len(ratios)==12 and len(table)==16,"Row counts")
    left=[13,74,135]
    axes=[axis(f,x,17.5,45.6,36.6,m) for x,m in zip(left,"abc")]
    ylabels=["Efficiency (AOD month per Tg S)","SAOD integral (AOD month)","Ratio of medians (536/540)"]
    for i,ax in enumerate(axes):
        x=left[i]
        letter(ax,x-11.6,3.55,"abc"[i])
        check(np.all(levels > 0),"Log pressure requires positive values")
        ax.set_xscale("log")
        ax.set(xlim=(25,185),xlabel="Injection pressure (hPa)",ylabel=ylabels[i])
        ax.set_xticks(levels,labels=[str(p) for p in levels])
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        twin=ax.secondary_xaxis("top")
        twin.set_xticks(levels,labels=["23.85","16.18","13.61"])
        twin.xaxis.set_minor_locator(ticker.NullLocator())
        twin.tick_params(labelsize=6.1,length=2,pad=2,colors=gray)
        twin.spines["top"].set_color(light)
        twin.spines["top"].set_linewidth(.45)
        for p in (levels if i<2 else []):
            ax.axvline(p,color="#DBE0E2",lw=.42,zorder=-2)
        centered(f,x+17.9,14.8,"Height (km)",5.9,color=gray)
        fmt_decimal(ax)
    for j,(label,mark,fill,x) in enumerate([("536 Jan","o",True,13),("Jul","o",False,28)]):
        symbol(f,x,3.55,mark,CO["536"],None if fill else "white")
        text(f,x+2.4,3.55,label,6.3,"bold")
    key(f,38,3.55,6,CO["540"],.82,(0,(3,2)))
    text(f,45.5,3.55,"540",6.3,"bold")
    text(f,12,8,"30–90°N, median and 5–95% interval",6.0,color=gray)
    text(f,73,3.55,"30 hPa",6.4,"bold")
    text(f,83,3.55,"Jan and Jul coincide",6.3)
    text(f,73,8,"540 CE reference at 30 hPa",6.0,color=gray)
    for x,marker,lab in [(135,"o","Jan"),(148,"^","Jul")]:
        symbol(f,x,3.55,marker,ink)
        text(f,x+2.5,3.55,lab,6.3,"bold")
    for x,fill,lab in [(135,True,"Efficiency"),(153,False,"Integral")]:
        symbol(f,x,8,"o",ink,None if fill else "white")
        text(f,x+2.5,8,lab,6.2)
    a,b,c=axes
    a.set(ylim=(0,.5),yticks=np.arange(6)*.1)
    b.set(ylim=(0,13),yticks=np.arange(0,13,2))
    c.set(ylim=(.6,2.4),yticks=[.6,1,1.4,1.8,2.2])
    c.axhline(1,color=gray,lw=.6,ls=(0,(3,2)))
    report["same_month_comparisons"]=[]
    data=np.empty((2,3,2))
    for i,k in enumerate(variables):
        ax=axes[i]
        def q(sc):
            return triple(choice(table,scenario_id=sc,metric=k))
        lo,mid,hi=q(scens[1])
        check([lo,mid,hi]==q(scens[1].replace("JAN","JUL")),"540 month overlap")
        ax.axhspan(lo,hi,fc=tint(CO["540"],.17),lw=0)
        ax.axhline(mid,color=CO["540"],lw=.8,ls=LS["540"])
        for j,p in enumerate(levels):
            for m,mo in enumerate(months_used):
                sc=f"536_C56_H{p}_{mo}"
                ref=f"540_C15_H30_{mo}"
                vals=q(sc)
                check(0<vals[0] and vals[2]<ax.get_ylim()[1],"Clipping")
                r=choice(ratios,scenario_536=sc,metric=k)
                check(r["reference_540"]==ref,"Wrong reference month")
                ratio=float(r["ratio_of_medians"])
                data[i,j,m]=ratio
                check(abs(ratio-vals[1]/q(ref)[1])<.00006 and .6<ratio<2.4,"Stored ratio")
                display=p if p==30 else p*np.exp([-.063,.063][m])
                report["same_month_comparisons"].append(dict(**r,q536=vals,q540=q(ref),pressure_hpa=p,display_position=display))
                if p==30 and m:
                    check(vals==q(scens[0]) and data[i,j,0]==ratio,"536 month overlap")
                    continue
                points(ax,display,vals,"536",fill=not m,caps=2.7,ms=3.8)
                c.plot(display,ratio,marker=["o","^"][m],ms=4,mfc=ink if i==0 else "white",
                       mec=ink,mew=.72,ls="none",zorder=5)
    check(np.allclose(data,[[[2.1725]*2,[1.4597,1.5801],[1.279,1.2804]],
             [[1.4062]*2,[.9449,1.0228],[.8279,.8288]]],atol=.000001),"Pressure ratios")
    note(c,37,2.1725,f"{data[0,0,0]:.2f}",b=True,ha="left")
    note(c,37,1.4062,f"{data[1,0,0]:.2f}",ha="left")
    note(c,87,.81,f"{data[1,1,0]:.3f}",ha="right",b=True)
    note(c,106.5,1.19,f"{data[1,1,1]:.3f}",b=True)
    return dict(axes=axes,letters="abc",rows=[list("abc")])
