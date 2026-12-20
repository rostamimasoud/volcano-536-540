from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paper1_figure_tools import *

D="FigS1_chronology"
NAMES=["Figure2_Chronology_Registry.csv","Figure2_Event_Object_Registry.csv"]
def draw(f,opt,report):
    dates,obs=[S.records(opt.data/D/n) for n in NAMES]
    check(len(dates)==6 and len(obs)==5,"Registry counts")
    a=axis(f,23,8.7,61,23.5,"a")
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
    text(f,1.4,44.4,"b",8,"bold")
    text(f,7,44.4,"Event flux",6.3,"bold")
    eventkey(f,34,44.4,"536")
    eventkey(f,61,44.4,"540")
    for y in (47.1,57.4):span(f,6.8,y,79.7)
    for i,(reg,v1,v2) in enumerate([("Greenland","4 cores","4 cores"),("Antarctica","WAIS Divide only","4 cores")]):
        for pos,s in [(7,reg),(33,v1),(60,v2)]:
            text(f,pos,49.9+4.55*i,s,6.2)
    text(f,7,60.3,"Antarctic series",6.1,"bold")
    text(f,33,60.3,"13 of 21 with values in 527–546 CE",6.05)
    text(f,7,64.7,"540 composite",6.1,"bold")
    text(f,33,64.7,"14 Antarctic records",6.05)
    return dict(letters="ab",reason="Single timeline and independent evidence table")
