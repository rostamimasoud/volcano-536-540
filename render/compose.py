"""Draw the frozen selection from registered tables. No simulation or inference."""
import argparse
import csv
import hashlib
import importlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np
import matplotlib as mpl
mpl.use("Agg")
from matplotlib.collections import Collection
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Text
from matplotlib import colors

HOME = Path(__file__).resolve().parent
KEYS = "1 2 3 4 5 S1 S2 S3 S4 S5 S6".split()
MODULES = {"1":"plot_sites_isotopes","2":"plot_deposition_sulfur","3":"plot_optical_fields","4":"plot_efficiency","5":"plot_pressure","S1":"plot_chronology","S2":"plot_prior_correction","S3":"plot_optical_uncertainty","S4":"plot_particle_size","S5":"plot_longwave","S6":"plot_summer_context"}
LETTERS = ("abcde","abcd","abcdefg","abc","abc","ab","abcd","abcd","abcde","abcd","abc")
DIMENSIONS = [(183,110),(183,120),(183,164),(183,90),(183,70),(89,68),
              (183,110),(183,100),(183,108),(183,119),(183,77)]
DPI = [600,1200,600,1200,1200,1200,1200,600,600,1200,1200]
STYLE = {"font.family":"Arial","svg.fonttype":"none","pdf.fonttype":42,
         "svg.hashsalt":"536-540-selection-v1","lines.linewidth":.7,"axes.labelsize":6.8,
         "axes.labelpad":3.1,"axes.titlepad":2,"axes.formatter.useoffset":False,
         "figure.facecolor":"white","axes.facecolor":"white","savefig.facecolor":"white"}


def need(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def gcolor(c):
    if isinstance(c,str) and c in ("none","auto","face","inherit",""):return c
    try:
        rgb=colors.to_rgba(c)
    except ValueError:
        return c
    # Perceptual luminance for the colour scales, separate ink densities for event keys.
    value=.2126*rgb[0]+.7152*rgb[1]+.0722*rgb[2]
    value={"#c0703a":.49,"#1f4e6e":.15,"#387d76":.43}.get(colors.to_hex(rgb),value)
    return (value,value,value,rgb[3])


def garray(a):
    a=np.asarray(a).copy()
    if a.size==0:
        return a
    a[:,:3]=(a[:,:3]@np.array([.2126,.7152,.0722]))[:,None]
    return a


def gray_ink(fig):
    # Operate on drawing instructions and artist colours before export.
    for ax in fig.axes:
        ax.tick_params(which="both",colors="#242424")
        if ax.get_label().startswith("scale"):
            ax.tick_params(colors="#393939")
    text_inks=[(t,gcolor(t.get_color())) for t in fig.findobj(Text)]
    for art in fig.findobj():
        if isinstance(art,Line2D):
            art.set_color(gcolor(art.get_color()))
            art.set_markeredgecolor(gcolor(art.get_markeredgecolor()))
            art.set_markerfacecolor(gcolor(art.get_markerfacecolor()))
        elif isinstance(art,Text):
            art.set_color(gcolor(art.get_color()))
        elif isinstance(art,Patch):
            art.set_edgecolor(gcolor(art.get_edgecolor()))
            art.set_facecolor(gcolor(art.get_facecolor()))
        elif isinstance(art,Collection):
            if art.get_array() is not None and art.get_cmap() is not None:
                cm=art.get_cmap()
                new=colors.ListedColormap(garray(cm(np.arange(cm.N))))
                new.set_bad(gcolor(cm.get_bad()))
                art.set_cmap(new)
            else:
                art.set_facecolor(garray(art.get_facecolor()))
            if not getattr(art,"_edge_is_mapped",False):
                art.set_edgecolor(garray(art.get_edgecolor()))
    # A colormap change can reset inline contour labels. Restore the chosen contrast.
    for t,col in text_inks:
        t.set_color(col)
    fig.canvas.draw()


def by_text(items,old):
    matched=[a for a in items if a.get_text()==old]
    need(len(matched)==1,"Text lookup "+old)
    return matched[0]


def dimensions(key):
    idx=KEYS.index(key)
    return (*DIMENSIONS[idx],DPI[idx],LETTERS[idx])


def prepare(key, temp, cache):
    src=ROOT/"figures"/MODULES[key][5:]/"inputs.csv"
    if key=="S5":
        src=ROOT/"catalog"/"diagnostic_inputs.csv"
    rows=base.rows(src)
    for row in rows:
        path=(ROOT/row["repository_file"]).resolve(strict=True)
        need(path.is_relative_to(ROOT) and sha(path)==row["sha256"],row["id"])
    if key=="1":
        land=json.loads((ROOT/"catalog"/"figures.json").read_text(encoding="utf8"))["sites_isotopes"]["land"]
        need(all(sha(cache/f)==digest for f,digest in land.items()),"Natural Earth 50m land cache")
    # The event counts and pressure labels refer to two master tables.
    if key in ("1","S1","5"):
        ident="T07" if key=="5" else "T01"
        extra,=[v for v in base.rows(ROOT/"catalog"/"datasets.csv") if v["id"]==ident]
        p=(ROOT/extra["repository_file"]).resolve(strict=True)
        need(p.is_relative_to(ROOT) and sha(p)==extra["sha256"],ident)
        meta=base.rows(p)
        if ident=="T01":
            sites={(year,reg):[i["Core"] for i in meta if i["Event"]==year
                and i["Hemisphere"]==reg and i["Quantitative_Member"]=="YES"]
                for year in ("536","540") for reg in ("Greenland","Antarctica")}
            need([len(v) for v in sites.values()]==[4,1,4,4]
                 and sites["536","Antarctica"]==["WAIS"],"Quantitative deposition sample")
        else:
            top={(int(r["pressure_hPa"]),format(float(r["height_km"]),".2f"))
                 for r in meta if r["scenario_id"].startswith("536_C56_")}
            need(top=={(30,"23.85"),(100,"16.18"),(150,"13.61")},"Input heights")
        rows.append(extra)
    if key!="S5":
        base.materialize(temp,key)
    return {row["id"]:row["sha256"] for row in rows}


def map_profiles(f,opt,report):
    """Selected Fig. 3. Use all 70 saved heights and label the height trace separately."""
    from figure_tools import (axis, bar, check, eventkey, events, field, fmt_decimal,
        gray, grid, latitude, letter, months, scens, S, text, tint, triple, CO, LS, M)
    from plot_optical_fields import DIR, NAMES, curve, annotate
    d=opt.data/DIR
    pos=[12,94]
    top=[8,51,94]
    axes=[axis(f,pos[i%2],top[i//2],65,37 if i>=4 else 30,k) for i,k in enumerate("abcdef")]
    for i,ax in enumerate(axes):
        letter(ax,pos[i%2]-10.8,top[i//2]-4.4,"abcdef"[i])
    for j,ev in enumerate(events):
        ax=axes[j]
        eventkey(f,pos[j],3.6,ev)
        text(f,pos[j]+17,3.6,"Draw 125",6.2,color=gray)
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
        report[ev].update(extinction_max=z.max(),full_km=[y.min(),y.max()],visible_km=[5,39.5],
                 prior_crop_nonzero=int(np.count_nonzero(z[outside])),
                 below8_max=z[y<8].max(),above35_max=z[y>35].max(),prior_window_max=z[~outside].max())
        ext=field(ax,x,y,z,np.arange(13)*.005,[.01,.03,.05])
        ext.set_rasterized(True)
        latitude(ax,"x")
        ax.set(ylim=(5,39.5),yticks=[5,10,15,20,25,30,35,39.5],ylabel="Altitude (km)")
        annotate(ax,([(.01,(8,21)),(.03,(51,21)),(.05,(70,13))],
                     [(.01,(-49,19)),(.03,(4,24))])[j])
    bar(f,164,8,3.4,30,sa,np.arange(8)/10,"SAOD at 550 nm",".1f")
    bar(f,164,94,3.4,37,ext,np.arange(7)/100,"Extinction at 550 nm (1/km)",".2f")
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
        ax.set_xlabel("Month index")
    for i,ev in enumerate(events):
        eventkey(f,162,55+6*i,ev,line=True)
    hax=axis(f,12,142,147,14,"g")
    letter(hax,1.2,138,"g")
    text(f,12,138,"Global extinction-weighted altitude (km)",6.5,"bold")
    for j,ev in enumerate(events):
        vals=[v for v in S.records(d/NAMES[-1]) if v["event"]==ev]
        t=np.array([float(r["month_node"]) for r in vals])
        h=np.array([float(r["global_extinction_weighted_altitude_km"]) for r in vals])
        check(np.array_equal(t,np.arange(37)) and h.min()>=15 and h.max()<=24,"Height")
        curve(hax,t,h,ev)
        eventkey(f,95+j*27,138,ev,line=True)
        report[ev]["weighted_km"]=[h.min(),h.max()]
    months(hax)
    hax.set(ylim=(15,24),yticks=[15,18,21,24],xlabel="")
    text(f,163,156,"Month index",6.05)
    return dict(axes=axes+[hax],letters="abcdefg",rows=[list(s) for s in ("ab","cd","ef")],cols=[list(s) for s in ("ace","bdf")])


def timeline(f,opt,report):
    """Selected Fig. S1. The timeline shares the data columns of its evidence table."""
    from figure_tools import (S, axis, check, letter, Rectangle, deep, CO, text, eventkey,
                                     gray, note, ink, light, M)
    from plot_chronology import D, NAMES
    dates,obs=[S.records(opt.data/D/n) for n in NAMES]
    check(len(dates)==6 and len(obs)==5,"Registry counts")
    a=axis(f,22.3,8.7,62,23.5,"a")
    letter(a,1.4,3.6,"a")
    text(f,8,3.6,"536 CE",6.35,"bold",color=deep["536"])
    for x,fill,label in [(21,False,"Old"),(36,True,"Revised")]:
        f.add_artist(Rectangle((x/89,1-4.5/68),5/89,1.8/68,transform=f.transFigure,edgecolor=deep["536"],
                            facecolor=CO["536"] if fill else "white",lw=.64))
        text(f,x+7,3.6,label,6.3)
    eventkey(f,61,3.6,"540","540 composite")
    a.set(xlim=(525,545),ylim=(-.6,4.3),xticks=[525,530,535,540,545],xlabel="Year (CE)")
    a.spines.left.set_visible(False)
    a.set_yticks([3.45,2, .75,0],["Greenland","Antarctica","Overlap","540 CE"])
    a.tick_params(axis="y",length=0,pad=4)
    a.set_axisbelow(True)
    a.grid(axis="x",lw=.36,color="#DCE1E5")
    report["windows"]=[]
    for r in dates:
        reg,scale=r["Region"],r["Chronology_Scale"]
        lo,hi=float(r["Start_CE"]),float(r["End_CE"])
        check(525<=lo<=hi<=545,"Dates outside axis")
        report["windows"].append(dict(region=reg,scale=scale,dates=[lo,hi],source=r["Source"]))
        if scale=="540_composite":
            check(lo==hi==540.3,"Composite date")
            a.plot(lo,0,marker="s",ms=3.75,color=CO["540"],ls="none")
            note(a,lo+1.0,0,"540.3",5.8,"left",color=deep["540"])
        elif reg=="Overlap":
            check(lo==537.66 and hi==538.5,"Window intersection")
            a.barh(.75,hi-lo,.35,left=lo,color=gray,lw=0)
        else:
            y=3.45 if reg=="Greenland" else 2
            old=scale=="old"
            a.barh(y+(.252 if old else -.252),hi-lo,.4,left=lo,color="white" if old else CO["536"],ec=deep["536"],lw=.62)
    report["evidence"]=[{k:r[k] for k in ("Event","Hemisphere","Evidence_Object","Core_Count")} for r in obs]
    check([r["Core_Count"].split()[0] for r in obs]==["4","1","13","4","14"] and "527-546" in obs[2]["Core_Count"],"Core registry")
    report["540_antarctic_flux"]="Four cores, T01 filtered by year 540 and Antarctica"
    b=axis(f,22.3,48.5,62,17.1,"b")
    b.set_axis_off()
    b.set(xlim=(0,62),ylim=(0,17.1))
    letter(b,1.4,44.4,"b")
    text(f,7,44.4,"Event flux",6.3,"bold")
    eventkey(f,34,44.4,"536")
    eventkey(f,61,44.4,"540")
    for y in (18.5,8.1):
        b.plot([-15.5,64.2],[y,y],color=light,lw=.4,clip_on=False)
    for i,(reg,v1,v2) in enumerate([("Greenland","4 cores","4 cores"),("Antarctica","WAIS Divide","4 cores")]):
        for pos,s in [(7,reg),(33,v1),(60,v2)]:
            note(b,pos-22.3,15.7-4.55*i,s,6.2,"left")
    for y,title,v in [(5.3,"Annual series","13 of 21 in Antarctica, 527–546 CE"),
                      (.85,"540 composite","14 Antarctic records")]:
        note(b,7-22.3,y,title,6.05,"left",True)
        note(b,33-22.3,y,v,6.05,"left")
    return dict(axes=[a,b],letters="ab",rows=[],cols=[list("ab")])


def particles(f,opt,report):
    """Selected Fig. S4. Use five explicit panel labels and retain all stored masks."""
    from figure_tools import (axis, bar, check, choice, eventkey, events, field, gray, grid,
        latitude, letter, points, S, text, triple, ink, light, symbol)
    from plot_optical_fields import annotate
    from plot_particle_size import D, NAMES
    d=opt.data/D
    r=S.records(d/NAMES[0])
    check(len(r)==30,"Expected 30 intervals")
    groups=[("536",46,30),("536",56,30),("536",56,100),("536",56,150),("540",15,30)]
    upper=[axis(f,x,10,46,29,k) for x,k in zip([13,74,135],"abc")]
    for j,ax in enumerate(upper):
        letter(ax,1.4+61*j,3.9,"abc"[j])
    eventkey(f,13,3.9,"536")
    eventkey(f,30,3.9,"540")
    for i,mo in enumerate(["January","July"]):
        symbol(f,74+i*20,3.9,"o",ink,"white" if i else None)
        text(f,76.5+i*20,3.9,mo,6.25)
    text(f,135,3.9,"Median and 5–95% interval",6.2,color=gray)
    text(f,91.5,49.6,"Injection latitude and pressure (hPa)",6.0,ha="center",color=gray)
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
        ax=axis(f,left,59,65,41,"de"[i])
        lower.append(ax)
        letter(ax,left-10.7,54,"de"[i])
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
    return dict(axes=upper+lower,letters="abcde",rows=[list("abc"),list("de")])


def longwave(fig, folder, report):
    """Controlled longwave comparison for Fig. S5. Reads three completed B4 tables."""

    from matplotlib.lines import Line2D
    from matplotlib.transforms import ScaledTranslation
    from figure_tools import CO as COLOURS, M as MARK, ink as INK, S, check

    GRID = "#D5DFE3"
    def table(name):
        return S.records(folder / name)

    axes = fig.subplots(2,2)
    fig.subplots_adjust(left=.107,right=.982,top=.895,bottom=.10,hspace=.63,wspace=.32)
    for ax,letter in zip(axes.flat,"abcd"):
        ax.set_label(letter)
        ax.set_axisbelow(True)
        ax.tick_params(length=3,pad=3)
        ax.text(0,1,letter,transform=ax.transAxes+ScaledTranslation(-46/72,14/72,fig.dpi_scale_trans),
                ha="left",va="center",fontweight="bold",fontsize=8)
    a,b,c,d = axes.flat
    profile = table("profile.csv")
    p = np.array([float(r["pressure_hPa"]) for r in profile])
    check(len(p)==48 and all(abs(float(r["low_536_pct"])-float(r["low_540_pct"]))<1e-10 for r in profile),
          "Low-control overlap")
    if p[0]!=0 or np.any(p[1:] <= 0) or np.any(np.diff(p)<=0):
        raise ValueError("positive pressure required below top interface")
    a.set_yscale("log")
    a.set(ylim=(1120,1),xlim=(-2,102),xticks=[0,20,40,60,80,100],
          xlabel="Cumulative absorption optical depth (%)",ylabel="Pressure (hPa)")
    a.set_yticks([1,10,100,250,1000],labels=["1","10","100","250","1,000"])
    for event in COLOURS:
        for name in ("low_","native_"):
            q=np.array([float(r[name+event+"_pct"]) for r in profile])
            check(np.all(q[p<1]==0) and np.all(np.diff(q)>=-1e-10), "Cumulative axis")
    report["pressure_interfaces"] = {"all":len(p), "in_axis":int((p>=1).sum()),
                                      "reason":"The logarithmic axis starts at 1 hPa. All smaller pressures carry zero cumulative absorption."}
    a.minorticks_off()
    a.axhline(250,color="#BDC5CC",lw=.6,ls=(0,(3,2)))
    for year,col in COLOURS.items():
        series = [float(r["native_"+year+"_pct"]) for r in profile]
        a.plot(series[1:],p[1:],lw=1.05,color=col,ls="-" if year=="536" else (0,(4,1.6)),
               label=year+" CE")
    a.plot([float(r["low_536_pct"]) for r in profile][1:],p[1:],color="#545C61",
           ls=(0,(1,1.3)),lw=.95,label="Low placement")
    a.legend(loc="lower left",bbox_to_anchor=(0,1.055),ncols=3,handlelength=2.1,borderaxespad=0,
             columnspacing=1.45,handletextpad=.55)
    bands = table("thermal_bands.csv")
    data = {y:[float(r["V2_minus_V1_pct"]) for r in bands if r["event"]==y] for y in COLOURS}
    x = np.arange(1,17)
    for y,series in data.items():
        check([int(r["band"]) for r in bands if r["event"]==y]==list(x) and min(series)>-12 and max(series)<95, "Band order or limits")
    b.set(xlim=(.4,16.6),xticks=x,ylim=(-12,95),yticks=[0,20,40,60,80],
          xlabel="Longwave band",ylabel="Change in absorption depth (%)")
    b.grid(axis="y",color=GRID,lw=.5)
    b.axhline(0,color="#91989E",lw=.7)
    b.vlines(x,data["540"],data["536"],lw=.9,color="#87949E")
    for y,col in COLOURS.items():
        b.plot(x,data[y],ls="none",marker=MARK[y],ms=4,color=col,mec="white",mew=.4,label=y+" CE")
    b.legend(loc="lower left",bbox_to_anchor=(0,1.055),ncols=2,handlelength=1.,borderaxespad=0)
    b.text(.99,1.105,"V2 relative to V1",ha="right",va="center",transform=b.transAxes,fontsize=6.4,color=INK)
    flux = table("fixed_profile_lw.csv")
    for ax,region,label in ((c,"GLOBAL","Global"),(d,"NHET","30–90°N")):
        rows = {(r["thermal"],r["event"]):r for r in flux if r["period"]=="ANNUAL" and r["region"]==region}
        tags = [("V1","536"),("V1","540"),("V2","536"),("V2","540")]
        levels = [3.3,2.4,1.1,.2]
        ax.set(xlim=(0,24.4),xticks=[0,5,10,15,20],ylim=(-.3,3.8),ylabel=label,
               xlabel="Reduction in outgoing longwave flux (W/m²)")
        ax.set_yticks(levels,labels=[f"{v}   {y}" for v,y in tags])
        ax.tick_params(axis="y",length=0,pad=5)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="x",color=GRID,lw=.5)
        ax.axhline(1.75,color=GRID,lw=.55)
        for (v,y),pos in zip(tags,levels):
            row = rows[v,y]
            lo,hi = float(row["low_Wm2"]),float(row["native_Wm2"])
            check(0<=lo<=hi<22, "Outgoing flux limits")
            col = COLOURS[y]
            ax.plot([lo,hi],[pos,pos],lw=.95,color=col)
            for val,face in ((lo,"white"),(hi,col)):
                ax.plot(val,pos,marker=MARK[y],ms=4.4,mfc=face,mec=col,mew=.85,ls="none")
            ax.annotate(f"{hi:.2f}",xy=(hi,pos),xytext=(5,0),textcoords="offset points",
                        va="center",ha="left",fontsize=6.6,color=INK)
        handles = [Line2D([],[],ls="none",marker="o",ms=4,mec=INK,mfc=face,label=title)
                   for face,title in (("white","Low placement"),(INK,"Native placement"))]
        ax.legend(handles=handles,loc="lower left",bbox_to_anchor=(0,1.055),ncols=2,
                  handlelength=1,borderaxespad=0)

    report["design"] = "One D125 history per event and a fixed temperature profile"
    report["thermal_comparisons"] = len(bands)
    report["annual_comparisons"] = sum(r["period"]=="ANNUAL" and r["region"] in ("GLOBAL","NHET") for r in flux)
    check(report["annual_comparisons"]==8 and len(bands)==32, "B4 table rows")
    return dict(axes=list(axes.flat),letters="abcd",rows=[list("ab"),list("cd")],
                cols=[list("ac"),list("bd")])


def assemble(key,tmp,cache):
    w,h,dpi,letters=dimensions(key)
    opt=SimpleNamespace(data=tmp,map_cache=cache)
    record={"plate":key,"inputs":prepare(key,tmp,cache),"mm":[w,h],"dpi":dpi,"labels":letters}
    options={}
    supplemental=[]
    single_columns=[]
    if key=="2":
        m=importlib.import_module("plot_deposition_sulfur")
        fig,record["panels"]=m.assemble("B",m.old.load(tmp/"deposition_sulfur"))
        axes={a.get_label():a for a in fig.axes}
        need(len(axes)==6,"Fig. 2 plot, joint and marginal axes")
        by_text(axes["a"].texts,"No event-integrated\nvalue for 536 CE").set_text("540 CE only")
        brackets=[v for v in axes["a"].lines if list(v.get_xdata())==[68,70,70,68]]
        need(len(brackets)==1,"Last three cores")
        brackets[0].set_ydata([5.97,5.97,8.418,8.418])
        by_text(axes["a"].texts,"540 CE only").set_y(7.194)
        groups=[list("ab"),list("cd")]
        cols=[]
        selected=[axes[k] for k in "abcd"]
        supplemental.append(("mc","md"))
    else:
        fig=T.S.canvas(w,h)
        fig.set_dpi(210)
        mpl.rcParams.update(STYLE)
        name=MODULES[key]
        custom={"3":map_profiles,"S1":timeline,"S4":particles,"S5":longwave}
        draw=custom[key] if key in custom else importlib.import_module(name).draw
        result={}
        layout=draw(fig,ROOT/"climate"/"reference"/"b4" if key=="S5" else opt,result)
        record["panels"]=result
        axes={a.get_label():a for a in fig.axes}
        groups=layout.get("rows",[])
        cols=layout.get("cols",[])
        if key=="1":
            # Two separate maps, followed by counts, isotope fractions and source context.
            by_text(fig.texts,"b").set_text("c")
            by_text(fig.texts,"d").set_text("e")
            by_text(axes["c"].texts,"c").set_text("d")
            axes["c"].set_label("d")
            axes["south"].set_label("b")
            T.letter(axes["south"],60.9,4,"b")
            for t in fig.texts:
                if t.get_text()=="Antarctica" and t.get_position()[1]>.95:
                    t.set_x(68.5/183)
            groups=[list("ab")]
            record["arrangement"]="The two maps share dimensions. The counts, isotope plot and evidence table have complementary roles."
        if key=="4":
            by_text(fig.texts,"5–95%    |    Median ratio 536/540").set_text("5–95%   |   Ratio of medians, 536/540")
            by_text(fig.texts,"Asymmetry").set_text("N–S contrast")
        if key=="5":
            for lab in "abc":
                ax=axes[lab]
                bb=ax.get_position()
                ax.set_position([bb.x0,bb.y1-41.6/h,bb.width,41.6/h])
                by_text(ax.texts,lab).set_y(1+(17.5-3.55)/41.6)
            for t in fig.texts:
                if t.get_text()=="Height (km)":
                    t.set_text("Input z (km)")
                    t.set_x(t.get_position()[0]-.004)
        if key=="S2":
            groups=[list("cd")]
            cols=[list("bd")]
            single_columns.append(("a","marginal","c"))
            record["arrangement"]="The left-hand prior and marginal are stacked over the joint panel. Their outer edges are checked separately."
        if key=="S3":
            for ax in fig.axes:
                if ax.get_xlabel()=="Archived month": ax.set_xlabel("Month index")
        if key=="S6":
            # The two compact paired panels have the same scale. The 21-year
            # reconstruction needs more width and a separate anomaly axis.
            by_text(axes["a"].texts,"a").remove()
            by_text(axes["b"].texts,"b").remove()
            for t in list(fig.texts):
                if t.get_text() in ("MPI-ESM","10 paired members, 526–535 CE reference","European wheat grid","Alps box"):
                    t.remove()
            axes["b"].set_label("c")
            axes["alps"].set_label("b")
            for ax,x,k in zip([axes["a"],axes["alps"],axes["b"]],[4.2,39.2,79.8],"abc"):
                T.letter(ax,x,3.6,k)
            T.text(fig,12.5,3.6,"Wheat grid",6.5,"bold")
            T.text(fig,47.5,3.6,"Alps box",6.5,"bold")
            T.text(fig,12.5,10.4,"MPI-ESM, 10 pairs, 526–535 CE reference",6.15,color=T.gray)
            groups=[list("abc")]
            options["exemptions"]=[{"panels":["c"],"checks":["panel-width","horizontal-gutter"],
                    "reason":"Panel c carries 21 calendar years and its own y axis. The first two axes each show one two-year comparison."}]
        axes={a.get_label():a for a in fig.axes}
        selected=[axes[c] for c in ("ab" if key=="1" else letters)]
    fig.canvas.draw()
    record["rectangles"]={ax.get_label():[round(float(x),5) for x in np.array(ax.get_position().bounds)*[w,h,w,h]]
                          for ax in fig.axes}
    def align(labels,coords):
        bb=np.array([axes[c].get_position().bounds for c in labels])*[w,h,w,h]*72/25.4
        need(np.ptp(bb[:,coords],axis=0).max()<=1.5,"Misaligned "+str(labels))
    for seq in supplemental:align(seq,[1,2,3])
    for seq in single_columns:align(seq,[0,2])
    for seq in groups:align(seq,[1,3])
    for seq in cols:align(seq,[0,2])
    return fig,record,dict(axes=selected,panel_ids=[a.get_label() for a in selected],row_groups=groups,column_groups=cols,**options)


def clean_json(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,Path):return x.name
    raise TypeError(str(type(x)))


def save(fig,k,record,geometry,args):
    name="Fig"+k
    if args.mono:
        gray_ink(fig)
    need(all(not ax.get_title() for ax in fig.axes),"Titles belong in the figure notes")
    if args.audit:
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,**geometry,strict=True,require_panel_labels=True,
                tolerance_pt=1.5,gutter_tolerance_pt=1.5,json_out=args.out/(name+".alignment.json"))
    # Independent audit of the actual printed panel letters, including mixed tables.
    width,height=fig.mm
    labels={}
    for a in fig.findobj(Text):
        s=a.get_text().strip()
        if s in record["labels"] and len(s)==1 and a.get_fontweight()=="bold" and a.get_fontsize()==8:
            x,y=a.get_transform().transform(a.get_position())
            need(s not in labels,"Duplicate label "+s)
            labels[s]=[round(x*25.4/fig.dpi,5),round(height-y*25.4/fig.dpi,5)]
    need("".join(sorted(labels))==record["labels"],(name,labels))
    for seq in {"1":["abc","de"],"2":["ab","cd"],"3":["ab","cd","ef"],"4":["abc"],
                "5":["abc"],"S2":["ab","cd"],"S3":["ab","cd"],"S4":["abc","de"],
                "S5":["ab","cd"],"S6":["abc"]}.get(k,[]):
        need(np.ptp([labels[c][1] for c in seq])*72/25.4<=1.5, "Letter rows "+seq)
    if k=="S1":
        need(abs(labels["a"][0]-labels["b"][0])*72/25.4<=1.5,"Letter column")
    record["label_mm"]=labels
    record["ink"]="greyscale" if args.mono else "colour"
    record["geometry_kind"]="render_gate" if args.audit else "built_in_only"
    meta={"CreationDate":None,"ModDate":None,"Subject":"536 and 540 CE. "+name+" | See the separate figure notes."}
    fig.savefig(args.out/(name+".pdf"),dpi=600,metadata=meta)
    if not args.proof and not args.mono:
        fig.savefig(args.out/(name+".png"),dpi=record["dpi"])
        if args.tiff:
            fig.savefig(args.out/(name+".tiff"),dpi=record["dpi"],pil_kwargs={"compression":"tiff_lzw"})
        if args.svg:
            dest=args.out/(name+".svg")
            fig.savefig(dest,dpi=600,metadata={"Date":None})
            dest.write_text("\n".join(s.rstrip() for s in dest.read_text(encoding="utf8").splitlines())+"\n",
                            encoding="utf8",newline="\n")
    (args.out/(name+".json")).write_text(json.dumps(record,indent=2,ensure_ascii=False,
             default=clean_json,allow_nan=False)+"\n",encoding="utf8",newline="\n")


def main():
    global ROOT,base,T
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root",type=Path,default=HOME.parent)
    cli.add_argument("--out",type=Path,required=True,help="Use an empty directory outside the data tree.")
    cli.add_argument("--map-cache",type=Path,help="Local Natural Earth physical layer directory.")
    cli.add_argument("--audit",type=Path,help="Trusted directory containing audit_panel_alignment.py")
    cli.add_argument("--proof",action="store_true")
    cli.add_argument("--mono",action="store_true")
    cli.add_argument("--tiff",action="store_true")
    cli.add_argument("--svg",action="store_true")
    cli.add_argument("keys",nargs="*")
    args=cli.parse_args()
    ROOT=args.root.resolve(strict=True)
    args.out=args.out.resolve()
    need(all(not args.out.is_relative_to(ROOT/d) for d in ("data","render","figures","archive","climate","scripts")),
         "Choose a fresh output directory outside stored releases and inputs")
    need(not args.out.exists() or not any(args.out.iterdir()),"Use a new empty destination")
    keys=args.keys or KEYS
    need(set(keys)<=set(KEYS) and len(keys)==len(set(keys)), "Unknown or repeated plate")
    sys.path[:0]=[str(HOME),str(ROOT/"scripts"),str(ROOT/"scripts"/"figures")]
    if args.audit:
        sys.path.insert(0,str(args.audit.resolve(strict=True)))
    import render as base_render
    base=base_render
    need(base.ROOT==ROOT,"Repository location")
    T=base.T
    if '1' in keys and not args.map_cache:
        import cartopy
        args.map_cache=Path(cartopy.config["data_dir"])/"shapefiles"/"natural_earth"/"physical"
    args.out.mkdir(parents=True,exist_ok=True)
    for k in keys:
        with tempfile.TemporaryDirectory(dir=args.out) as work:
            figure,record,geometry=assemble(k,Path(work),args.map_cache)
            save(figure,k,record,geometry,args)
            figure.clear()
            print("Fig"+k,record["ink"],record["labels"],record["mm"],flush=True)


if __name__=="__main__":
    main()
