"""Two design proofs for the deposition and conditional sulfur comparison.
Only renders the six frozen figure exports.
"""
import argparse
import hashlib
import importlib.util
from io import BytesIO
import json
from pathlib import Path
import sys
import warnings
from xml.etree import ElementTree

import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
reader = importlib.util.spec_from_file_location("frozen_deposition", HERE / "deposition_inputs.py")
old = importlib.util.module_from_spec(reader)
reader.loader.exec_module(old)
S = old.S
from matplotlib import colors, ticker, patheffects
from matplotlib.patches import Rectangle
from matplotlib.transforms import blended_transform_factory
from matplotlib.lines import Line2D

events = ("536", "540")
deep = {"536": "#884320", "540": "#163B56"}
ink, gray = S.INK, "#444E55"
mm = 25.4 / 72
width_mm = 183
check = S.check
stem = "Paper1_Fig2_DepositionSulfur_v2"
style = {"font.family": ["Arial"], "pdf.fonttype": 42, "svg.fonttype": "none",
         "svg.hashsalt": "core-comparison", "xtick.labelsize": 6.25,
         "ytick.labelsize": 6.5, "axes.labelsize": 7, "lines.linewidth": 0.65}


def words(fig, x, y, s, size=6.5, bold=False, align="left", color=ink):
    return S.text(fig, x, y, s, size, "bold" if bold else "normal", align, color=color)


def row_text(ax, x, y, label, weight="normal", align="left", fs=6.35, color=ink):
    ax.text(x / width_mm, y, label, va="center", ha=align, fontweight=weight,
            fontsize=fs, color=color, clip_on=False,
            transform=blended_transform_factory(ax.figure.transFigure, ax.transData))


def rich(fig, x, y, pieces):
    """Centre a short label with real, selectable sub- or superscripts."""
    objects = [words(fig, 0, y+dy, string, font) for string, font, dy in pieces]
    renderer = fig.canvas.get_renderer()
    widths = [o.get_window_extent(renderer).width * 25.4 / fig.dpi for o in objects]
    left = x - (sum(widths)+0.12*(len(widths)-1))/2
    for artist, w in zip(objects, widths):
        artist.set_x(left / width_mm)
        left += w + 0.12


def tag(fig, x, y, sym, color, fill=True, ms=3.3):
    fig.add_artist(Line2D([x/183], [1-y/120], lw=0, marker=sym, markersize=ms,
                          markeredgewidth=0.65, markerfacecolor=color if fill else "white",
                          markeredgecolor=color, transform=fig.transFigure))


def guide(ax, y):
    ax.axhline(y, lw=0.38, color="#CBD0D3", zorder=0)


def sites(fig, layout, names, core, facts):
    pair = layout == "B"
    axes = []
    # Distinct x coordinates always represent actual measurements. Only the row is dodged.
    positions = [(21.0, 63.0, 3.2)] if pair else [(16.0, 33.0, 4.6), (54.5, 33.0, 51.0)]
    for idx, (x, width, key_x) in enumerate(positions):
        ax = S.axes(fig, x, 8.6, width, 42.0, "ab"[idx])
        axes.append(ax)
        S.letter(ax, key_x, 4.25, "ab"[idx])
        ax.set(xlim=(0, 120), ylim=(8.56, 0.44),
               xticks=range(0,121,20 if pair else 30))
        ax.set_yticks([n for n, _ in names], ["WAIS Divide" if name == "WAIS" else name for _, name in names])
        ax.tick_params(axis="y", length=0, pad=3.3, labelleft=idx == 0)
        guide(ax, 4.50)
        if not pair:
            ev = events[idx]
            tag(fig, x+0.8, 4.25, "o", S.COLOUR[ev], True, 3.2)
            tag(fig, x+3.8, 4.25, "^", S.COLOUR[ev], True, 3.2)
            words(fig, x+6.3, 4.25, ev+" CE", 6.8, True)
            words(fig, x+17.6, 4.25, f"({sum(r['Event']==ev for r in core)} cores)", 6.1, color=gray)
        for r in core:
            ev = r["Event"]
            if not pair and ev != events[idx]:
                continue
            k = int(r["Display_Order"])
            yy = k+((-0.194 if ev=="536" else 0.194) if pair else 0)
            v, u = float(r["Value"]), float(r["Uncertainty"])
            shape = "o" if r["Hemisphere"] == "Greenland" else "^"
            col = S.COLOUR[ev]
            inside = "white" if pair and ev=="540" else col
            # Limit the symbol width to preserve a visible gap to both cap centres.
            cap_stroke = 0.36 if not pair else 0.48
            stroke = 0.3 if not pair else 0.62
            bar_span = 2*u*width/120
            size = min((3.05 if shape == "o" else 3.35) if pair else 2.60,
                       bar_span/mm - cap_stroke - stroke - (1.0 if pair else 0.88))
            check(size > 1.35, "Need a wider deposition axis")
            ax.errorbar(v, yy, xerr=u, ecolor=deep[ev], fmt="none", elinewidth=0.58,
                        capsize=1.7 if pair else 1.63, capthick=cap_stroke, zorder=2)
            ax.plot(v, yy, marker=shape, ms=size, ls="none", mfc=inside, mec=col,
                    mew=stroke, zorder=3)
            facts["core_marks"].append(dict(site=r["Core"], event=ev, x=v, row=yy, u=u,
                span_mm=bar_span, marker_path_mm=size*mm, outline_pt=stroke,
                cap_pt=cap_stroke, clearance_mm_per_side=(bar_span-(size+stroke+cap_stroke)*mm)/2))
    if pair:
        for xx, ev in zip((21.0, 55.2), events):
            c = S.COLOUR[ev]
            tag(fig, xx+0.8, 4.25, "o", c, ev=="536")
            tag(fig, xx+3.8, 4.25, "^", c, ev=="536")
            words(fig, xx+6.35, 4.25, ev + " CE", 6.8, True)
            words(fig, xx+17.6, 4.25, f"({sum(r['Event']==ev for r in core)} cores)", 6.1, color=gray)
        for yy, label in [(19.32,"Greenland"),(39.95,"Antarctica")]:
            S.text(fig,3.95,yy,label,6.1,"normal","center",rotation=90,rotation_mode="anchor",color=gray)
        axes[0].plot([68,70,70,68], [6,6,8,8], lw=0.4, color="#7D888E")
        axes[0].text(74, 7, "No event-integrated\nvalue for 536 CE", fontsize=6.05,
                     va="center", color=gray, linespacing=1.25)
        label_x = 52.50
    else:
        axes[0].plot([6,9,9,6],[6,6,8,8],lw=0.4,color="#7D888E")
        axes[0].text(16, 7, "No event-integrated value", va="center", fontsize=5.85, color=gray)
        for xx, sym, label in [(52.8,"o","Greenland"),(70.5,"^","Antarctica")]:
            tag(fig, xx, 57.25, sym, gray, True, 2.75)
            words(fig, xx+2.2, 57.25, label, 6.25)
        label_x = 32.45
    rich(fig, label_x, 57.25, [("Sulfate deposition (kg km",7,0),("−2",5.5,-0.85),(")",7,0)])
    return axes


def branches(fig, layout, data, facts):
    pair = layout == "B"
    k = "b" if pair else "c"
    left = 116.0 if pair else 114.5
    end = 179
    ax = S.axes(fig, left, 8.6, end-left, 42.0, k)
    S.letter(ax, 94.7 if pair else 92.25, 4.25, k)
    ax.set(xlim=(0,55),ylim=(8.04,0.36),xticks=range(0,51,10),yticks=[])
    ax.set_xlabel("Injected sulfur, V (Tg S)", labelpad=5.0)
    words(fig,102.0,4.25,"Posterior",6.15,True)
    for x, width, name in [(114.5,1.0,"68%"),(128.9,0.42,"95%")]:
        S.keyline(fig,x,4.25,5.6,ink,width)
        words(fig,x+6.8,4.25,name,6.2)
    tag(fig,146.8,4.25,"D",gray,False,2.8)
    words(fig,149.4,4.25,"eVolv2k (±1σ)",6.2)
    mapping = {r["label"]:r for r in data}
    base = ["536 main TF2","536 alternative TF1","536 alternative TF4","536 catalog v2/v4",
            "540 main TF1","540 counterfactual TF2","540 catalog v2/v4"]
    if pair:
        order = [0,4,1,2,5,3,6]
        yy = [0.91,1.88,3.14,4.11,5.08,6.35,7.32]
        for y in [2.51,5.715]:
            guide(ax,y)
        for y, name in [(0.91,"Main"),(3.14,"Alternative"),(6.35,"eVolv2k")]:
            row_text(ax,89.0,y,name,"bold",fs=6.1)
    else:
        order = list(range(7))
        yy = [0.96,1.96,2.96,3.96,5.36,6.36,7.36]
        guide(ax,4.66)
        for y, event in [(0.96,"536"),(5.36,"540")]:
            row_text(ax,92.25,y,event,"bold",fs=6.5)
    for y,i in zip(yy,order):
        r = mapping[base[i]]
        ev,role = r["event"],r["role"]
        col = S.COLOUR[ev]
        val = float(r["median_TgS"])
        lo,hi = float(r["q16"]),float(r["q84"])
        main,ref = role=="primary",role=="catalog"
        if pair:
            row_text(ax,102.6,y,ev,fs=6.25)
            if not ref:
                row_text(ax,left-1.7,y,base[i][-3:],align="right",fs=6.35)
        else:
            label = "eVolv2k" if ref else base[i][-3:]+(" (main)" if main else "")
            row_text(ax,left-1.8,y,label,align="right",fs=6.25)
        if ref:
            ax.errorbar(val, y, xerr=[[val-lo],[hi-val]], color=gray, fmt="D",
                        mec=gray,mfc="white",mew=0.55,markersize=3,elinewidth=0.55,capsize=1.65)
        else:
            l,h = float(r["q02_5"]),float(r["q97_5"])
            # Give both intervals an explicit and consistent weight hierarchy.
            ax.plot([l,h],[y,y],color=deep[ev],lw=0.4,solid_capstyle="butt")
            ax.plot([lo,hi],[y,y],color=col,lw=1.0,solid_capstyle="butt")
            ax.plot(val,y,marker=S.MARKER[ev],ms=4.1 if main else 3.5,mec=col,mew=0.8,
                    mfc=col if main else "white",ls="none")
            if i in (0,1,4):
                ax.text(h+1.65,y,f"{val:.2f}",ha="left",va="center",
                        fontweight="bold" if main else "normal",fontsize=6.8,color=ink)
        facts["display_order"].append(base[i])
    return ax

def key(fig, x, y, ev, branch, layout):
    # A single row of symbol definitions. Event identity uses a symbol rather than a dash.
    tag(fig,x+9.7,y,S.MARKER[ev],S.COLOUR[ev],True,3.25)
    words(fig,x+12.2,y,ev+" CE, "+branch,6.7,True)
    if layout == "B":
        return
    c = deep[ev]
    for offset,ls,p in [(31.3,"-","68%"), (43.4,(0,(3,2.7)),"95%")]:
        S.keyline(fig,x+offset,y,4.15,c,0.65,ls)
        words(fig,x+offset+5.4,y,p,6.1)


def optical_key(fig, x, y, ev):
    for dy, ls, label, color, width in [(0,"-","Quadrature",S.COLOUR[ev],0.96),
            (3.25,(0,(4,3.5)),"Archived MCMC",ink,0.46)]:
        S.keyline(fig,x,y+dy,4.5,color,width,ls)
        words(fig,x+5.8,y+dy,label,5.75)


def group_key(fig):
    y=116.15
    words(fig,22.0,y,"Joint credible regions",6.3,True)
    for x,p,ls,fill in [(48.5,"68%","-","#C1CDD2"),(63.0,"95%",(0,(3,2.7)),"#ECF0F1")]:
        fig.add_artist(Rectangle((x/183,1-(y+0.93)/120),5.2/183,1.86/120,
                                 ec=gray,fc=fill,ls=ls,lw=0.5,transform=fig.transFigure))
        words(fig,x+6.7,y,p,6.2)
    words(fig,82.5,y,"Marginal posterior",6.3,True)
    for x,ls,desc,w in [(105.8,"-","Corrected quadrature",0.96),(139.0,(0,(4,3.5)),"Archived MCMC",0.52)]:
        S.keyline(fig,x,y,6,ink,w,ls)
        words(fig,x+7.45,y,desc,6.2)


def distributions(fig, layout, grid, facts):
    pair = layout == "B"
    mains, sides = [], []
    if pair:
        group_key(fig)
    for ev,dx,k in zip(events,(0.,91.5),"cd" if pair else "de"):
        branch = "TF2" if ev=="536" else "TF1"
        R,V,Z,l68,l95,marginal,rlim,vlim = grid[ev]
        check(not np.any(R<=0), "Non-positive data on log axis")
        ax = S.axes(fig,dx+13.2,68.0 if pair else 71.6,52.0 if pair else 49.5,35.0 if pair else 37.4,k)
        mains.append(ax)
        y_key = 63.3 if pair else 65.60
        S.letter(ax,dx+3.2,y_key,k)
        key(fig,dx,y_key,ev,branch,layout)
        ax.set_xscale("log")
        ax.set(xlim=rlim,ylim=vlim)
        ticks = [2,3,5,10,20,30,60] if ev=="536" else [1.3,1.5,1.8,2,2.4,2.9]
        ax.set_xticks(ticks,[str(t) for t in ticks])
        ax.xaxis.set_minor_locator(ticker.NullLocator())
        ax.set_yticks([16,20,24,28,32] if ev=="536" else [29,32,35,38,41])
        ax.set_ylabel("Injected sulfur, V (Tg S)",labelpad=2.8)
        rich(fig,dx+(39.2 if pair else 37.95),109.70 if pair else 115.85,
             [("Raw deposition ratio, R",7,0),("raw",5.5,0.64)])
        # Six filled bins. The two given boundaries are included exactly, without grid integration.
        target = np.array(colors.to_rgb(S.COLOUR[ev]))
        levels = [0,l95,(l95+l68)/2,l68,l68+(Z.max()-l68)/3,l68+2*(Z.max()-l68)/3,Z.max()]
        tint = (0,0.12,0.19,0.32,0.47,0.68) if not pair else (0,0.145,0.18,0.38,0.44,0.52)
        ax.contourf(R,V,Z,levels=levels,colors=[tuple(1-(1-target)*q) for q in tint],
                    antialiased=False)
        cs=ax.contour(R,V,Z,levels=[l95,l68],colors=[deep[ev]],linewidths=[0.58,0.7],
                      linestyles=[(0,(3,2.7)),"solid"])
        check(all(len(p.vertices)>5 and np.allclose(p.vertices[0],p.vertices[-1])
                  for p in cs.get_paths()),"Open or missing contour")
        if pair:
            side=S.axes(fig,dx+69.5,68.0,17.9,35.0,"m"+k)
            side.set(ylim=vlim,xlim=(0,0.25),yticks=[])
            side.set_xticks([0,0.1,0.2],["0","0.1","0.2"])
            side.set_xlabel("Density (per Tg S)",fontsize=6.25,labelpad=5.7)
            side.tick_params(axis="x",length=2.2,labelsize=5.9)
            side.spines["left"].set_linewidth(0.4)
            side.spines["left"].set_color("#9BA8AE")
            side.fill_betweenx(marginal[:,0],0,marginal[:,1],color=tuple(1-(1-target)*0.12),
                               linewidth=0)
            side.plot(marginal[:,1],marginal[:,0],color=S.COLOUR[ev],lw=1.0)
            side.plot(marginal[:,2],marginal[:,0],color=ink,lw=0.46,ls=(0,(4,3.5)),
                      path_effects=[patheffects.withStroke(linewidth=0.97, foreground="white")])
            check(np.allclose(ax.get_position().get_points()[:,1],side.get_position().get_points()[:,1]),
                  "Vertical alignment of V")
            check(ax.get_ylim()==side.get_ylim(),"Mismatched V range")
        else:
            side = S.axes(fig,dx+66.8,77.15,20.65,24.4,"m"+k)
            side.set(xlim=vlim,ylim=(0,0.25),yticks=[])
            side.set_xticks([16,24,32] if ev=="536" else [29,35,41])
            side.set_xlabel("V (Tg S)",fontsize=6.4,labelpad=2.2)
            side.tick_params(axis="x",length=2.1,labelsize=6)
            optical_key(fig,dx+65.55,64.1,ev)
            side.plot(marginal[:,0],marginal[:,1],color=S.COLOUR[ev],lw=1.0)
            side.plot(marginal[:,0],marginal[:,2],color=ink,lw=0.46,ls=(0,(4,3.5)),
                      path_effects=[patheffects.withStroke(linewidth=0.97, foreground="white")])
        sides.append(side)
    facts["marginal_orientation"]="V vertical and shared with the joint" if pair else "V horizontal"
    return mains,sides


def assemble(layout, source):
    names,core,rows,grid,facts = source
    facts.update(variant=layout,core_marks=[],display_order=[])
    fig=S.canvas(width_mm,120)
    S.mpl.rcParams.update(style)
    a=sites(fig,layout,names,core,facts)
    b=branches(fig,layout,rows,facts)
    lower, marginal=distributions(fig,layout,grid,facts)
    axes=a+[b]+lower+marginal
    fig.canvas.draw()
    check(len(facts["core_marks"])==13 and len(set(facts["display_order"]))==7,"Incomplete data")
    check(min(c["clearance_mm_per_side"] for c in facts["core_marks"]) > 0.14, "Inspect error caps")
    check(all(not a.get_title() for a in axes),"No panel titles")
    return fig,facts
