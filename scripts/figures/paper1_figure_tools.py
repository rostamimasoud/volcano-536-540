"""Portable drawing and QA helpers for Paper 1. Supply the frozen figure-data root."""
import sys, importlib.util, csv, json, argparse, warnings, runpy
from dataclasses import asdict
from pathlib import Path
from io import BytesIO
from xml.etree import ElementTree
import numpy as np
from PIL import Image

HERE=Path(__file__).resolve().parent
def module(path):
    spec=importlib.util.spec_from_file_location(path.stem,path)
    mod=importlib.util.module_from_spec(spec)
    sys.modules[path.stem]=mod
    spec.loader.exec_module(mod)
    return mod

S=module(HERE/'paper1_style.py')
from matplotlib import colors,ticker,patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory
from matplotlib import colormaps
events=("536","540")
CO=S.COLOUR
M=S.MARKER
LS={"536":"-","540":(0,(4,2))}
deep={"536":"#8D451D","540":"#153D55"}
ink=S.INK
gray="#495762"
light="#B7C2C7"
check=S.check
axis=S.axes
text=S.text
letter=S.letter
key=S.keyline
mm=25.4/72
scens=["536_C56_H30_JAN","540_C15_H30_JAN"]
def tint(co,t):
    return tuple(1-(1-np.array(colors.to_rgb(co)))*t)
def centered(f,x,y,s,fs=6.3,b=False,**kw):
    return text(f,x,y,s,fs,"bold" if b else "normal","center",**kw)

def symbol(f,x,y,marker,co,face=None,ms=3.3,edge=0.65):
    w,h=f.mm
    f.add_artist(Line2D([x/w],[1-y/h],transform=f.transFigure,marker=marker,ms=ms,
                 mfc=face or co,mec=co,mew=edge,ls="none",clip_on=False))

def eventkey(f,x,y,ev,desc=None,line=False):
    if line:
        key(f,x,y,7.2,CO[ev],0.95,LS[ev])
        symbol(f,x+3.6,y,M[ev],CO[ev],ms=2.85)
        off=9
    else:
        symbol(f,x,y,M[ev],CO[ev])
        off=2.4
    text(f,x+off,y,desc or ev+" CE",6.5,"bold")

def span(f,x,y,length,color="#CAD1D3",lw=0.4):
    key(f,x,y,length,color,lw)

def note(ax,x,y,s,fs=6.2,ha="center",b=False,**kw):
    return ax.text(x,y,s,fontsize=fs,ha=ha,va="center",fontweight="bold" if b else "normal",**kw)

def points(ax,x,vals,ev,fill=True,marker=None,caps=2.0,ms=3.6,stroke=0.7):
    lo,mid,hi=vals
    check(lo<=mid<=hi,"Quantile order")
    ax.errorbar(x,mid,yerr=[[mid-lo],[hi-mid]],fmt=marker or M[ev],ecolor=deep[ev],
        ms=ms,mfc=CO[ev] if fill else "white",mec=CO[ev],mew=stroke,elinewidth=0.68,
        capsize=caps,zorder=4)

def choice(rows,**conditions):
    row,=[r for r in rows if all(r[k]==v for k,v in conditions.items())]
    return row

def triple(row):
    q=[float(row[k]) for k in ("q05","median","q95")]
    check(q[0]<=q[1]<=q[2],"Quantile order")
    return q

def grid(path,alt=False,blanks=False):
    with path.open(encoding="utf-8-sig",newline="") as f:
        h,*rows=csv.reader(f)
    y=np.array([float(r[0]) for r in rows])
    if alt:
        check(h[0]=="altitude_km","Expected heights")
        x=np.array([float(n.removeprefix("lat")) for n in h[1:]])
    else:
        check(h[1:]==[f"m{i}" for i in range(37)] and h[0]=="latitude_deg_north","Expected months")
        x=np.arange(37)
    z=np.array([[np.nan if v=="" and blanks else float(v) for v in r[1:]] for r in rows])
    check(np.all(np.diff(x)>0) and np.all(np.diff(y)>0),"Axis orientation")
    check(z.shape==(len(y),len(x)) and (blanks or np.isfinite(z).all()),"Invalid grid")
    check(np.nanmin(z)>=0,"Unexpected negative field")
    return x,y,z

def latitude(ax,dimension="y"):
    loc=[-90,-60,-30,0,30,60,90]
    labels=["90°S","60°S","30°S","0°","30°N","60°N","90°N"]
    (ax.set_yticks if dimension=="y" else ax.set_xticks)(loc,labels)
    (ax.set_ylim if dimension=="y" else ax.set_xlim)(-90,90)

def months(ax):
    ax.set_xticks([0,6,12,18,24,30,36])
    ax.set_xlim(0,36)
    ax.set_xlabel("Time (months)")

def palette(levels,cmap="cividis"):
    return colormaps[cmap].resampled(len(levels)-1)

def field(ax,x,y,z,levels,lines,cmap="cividis",mask=False):
    check(np.nanmin(z)>=levels[0] and np.nanmax(z)<=levels[-1],"Colour clipping")
    m=palette(levels,cmap)
    cs=ax.contourf(x,y,np.ma.masked_invalid(z),levels=levels,cmap=m,corner_mask=not mask,
                   antialiased=False)
    if lines:
        within=[v for v in lines if np.nanmin(z)<v<np.nanmax(z)]
        if within:
            ax.contour(x,y,np.ma.masked_invalid(z),levels=within,corner_mask=not mask,
                       colors=["white" if v<0.53*levels[-1] else "#1E282C" for v in within],
                       linewidths=0.48)
    return cs

def bar(f,x,y,w,h,obj,ticks,title,fmt="g",horizontal=False):
    cb=axis(f,x,y,w,h,"scale"+str(len(f.axes)))
    c=f.colorbar(obj,cax=cb,orientation="horizontal" if horizontal else "vertical",
                 ticks=ticks,format=ticker.FuncFormatter(lambda val,pos:format(val,fmt)))
    cb.tick_params(length=2,pad=1.6,labelsize=5.9)
    c.outline.set_linewidth(0.35)
    c.set_label(title,fontsize=6.35,labelpad=2.5)
    return c

def fmt_decimal(ax,which="y"):
    (ax.yaxis if which=="y" else ax.xaxis).set_major_formatter(
        ticker.FuncFormatter(lambda t,p:f"{t:g}".replace("-","−")))

def dump(path,content):
    with path.open("x",encoding="utf8") as f:
        json.dump(content,f,indent=2,ensure_ascii=False,allow_nan=False,
                  default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item())
