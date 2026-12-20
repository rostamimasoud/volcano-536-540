"""Render a research diagnostic using the three compact B4 tables. No credentials or model files."""
import argparse
import csv
from pathlib import Path
import sys

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import ScaledTranslation
import numpy as np

ROOT = Path(__file__).resolve().parent/"reference"/"b4"
INK, GRID = "#222932", "#DFE4E6"
COLOURS = {"536":"#15527F","540":"#C65A26"}
MARK = {"536":"o","540":"^"}


def table(name):
    with (ROOT/name).open(encoding="utf-8",newline="") as f:
        return list(csv.DictReader(f))


def render(out, audit=None):
    mpl.rcParams.update({"font.family":"sans-serif","font.sans-serif":["Arial","Helvetica","DejaVu Sans"],
                         "font.size":7,"axes.labelsize":7.5,"xtick.labelsize":6.8,"ytick.labelsize":6.8,
                         "svg.fonttype":"none","pdf.fonttype":42,"ps.fonttype":42,"axes.linewidth":.65,
                         "axes.spines.top":False,"axes.spines.right":False,"text.color":INK,
                         "axes.labelcolor":INK,"xtick.color":INK,"ytick.color":INK,"axes.edgecolor":INK,
                         "legend.frameon":False,"legend.fontsize":6.8,"axes.axisbelow":True,
                         "xtick.major.width":.65,"ytick.major.width":.65,"axes.labelpad":4})
    fig,axes = plt.subplots(2,2,figsize=(183/25.4,119/25.4),dpi=300)
    fig.subplots_adjust(left=.107,right=.982,top=.895,bottom=.10,hspace=.63,wspace=.32)
    for ax,letter in zip(axes.flat,"abcd"):
        ax.tick_params(length=3,pad=3)
        ax.text(0,1,letter,transform=ax.transAxes+ScaledTranslation(-46/72,14/72,fig.dpi_scale_trans),
                ha="left",va="center",fontweight="bold",fontsize=9)
    a,b,c,d = axes.flat
    profile = table("profile.csv")
    p = np.array([float(r["pressure_hPa"]) for r in profile])
    if p[0]!=0 or np.any(p[1:] <= 0) or np.any(np.diff(p)<=0):
        raise ValueError("positive pressure required below top interface")
    a.set_yscale("log")
    a.set(ylim=(1120,1),xlim=(-2,102),xticks=[0,20,40,60,80,100],
          xlabel="Cumulative absorption optical depth (%)",ylabel="Pressure (hPa)")
    a.set_yticks([1,10,100,250,1000],labels=["1","10","100","250","1,000"])
    a.minorticks_off()
    a.axhline(250,color="#BDC5CC",lw=.6,ls=(0,(3,2)))
    for year,col in COLOURS.items():
        series = [float(r["native_"+year+"_pct"]) for r in profile]
        a.plot(series[1:],p[1:],lw=1.35,color=col,ls="-" if year=="536" else (0,(4,1.6)),
               label=year+" CE")
    a.plot([float(r["low_536_pct"]) for r in profile][1:],p[1:],color="#545C61",
           ls=(0,(1,1.3)),lw=1.15,label="Low placement")
    a.legend(loc="lower left",bbox_to_anchor=(0,1.055),ncols=3,handlelength=2.1,borderaxespad=0,
             columnspacing=1.45,handletextpad=.55)
    bands = table("thermal_bands.csv")
    data = {y:[float(r["V2_minus_V1_pct"]) for r in bands if r["event"]==y] for y in COLOURS}
    x = np.arange(1,17)
    b.set(xlim=(.4,16.6),xticks=x,ylim=(-12,95),yticks=[0,20,40,60,80],
          xlabel="Longwave band",ylabel="Absorption change, V2 vs V1 (%)")
    b.grid(axis="y",color=GRID,lw=.5)
    b.axhline(0,color="#91989E",lw=.7)
    b.vlines(x,data["540"],data["536"],lw=.9,color="#87949E")
    for y,col in COLOURS.items():
        b.plot(x,data[y],ls="none",marker=MARK[y],ms=4,color=col,mec="white",mew=.4,label=y+" CE")
    b.legend(loc="lower left",bbox_to_anchor=(0,1.055),ncols=2,handlelength=1.,borderaxespad=0)
    flux = table("fixed_profile_lw.csv")
    for ax,region,label in ((c,"GLOBAL","Global"),(d,"NHET","30–90° N")):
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
            col = COLOURS[y]
            ax.plot([lo,hi],[pos,pos],lw=1.1,color=col)
            for val,face in ((lo,"white"),(hi,col)):
                ax.plot(val,pos,marker=MARK[y],ms=4.4,mfc=face,mec=col,mew=.85,ls="none")
            ax.annotate(f"{hi:.2f}",xy=(hi,pos),xytext=(5,0),textcoords="offset points",
                        va="center",ha="left",fontsize=6.6,color=INK)
        handles = [Line2D([],[],ls="none",marker="o",ms=4,mec=INK,mfc=face,label=title)
                   for face,title in (("white","Low placement"),(INK,"Native placement"))]
        ax.legend(handles=handles,loc="lower left",bbox_to_anchor=(0,1.055),ncols=2,
                  handlelength=1,borderaxespad=0)
    fig.canvas.draw()
    if audit is not None:
        sys.path.insert(0,str(audit))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(fig,json_out=out/"alignment.json",
                    require_panel_labels=True,tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
        fig.savefig(out/"preview.png",dpi=300)
    fig.savefig(out/"diagnostic.pdf",metadata={"CreationDate":None,"ModDate":None})
    if audit is not None:
        fig.savefig(out/"diagnostic.tiff",dpi=1200,pil_kwargs={"compression":"tiff_lzw"})
    fig.savefig(out/"diagnostic.svg",metadata={"Date":None})
    fig.savefig(out/"diagnostic.png",dpi=1200)
    plt.close(fig)


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out",type=Path)
    ap.add_argument("--audit",type=Path)
    args=ap.parse_args()
    args.out.mkdir(exist_ok=True,parents=True)
    if any((args.out/n).exists() for n in ("diagnostic.pdf","diagnostic.png","diagnostic.svg","diagnostic.tiff")):
        ap.error("choose a new output directory")
    render(args.out,args.audit)
