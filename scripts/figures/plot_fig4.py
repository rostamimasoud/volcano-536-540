from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paper1_figure_tools import *

DIR="Fig4_efficiency_confinement"
NAMES=("fig4a_eta_and_asymmetry_summary.csv","fig4bcd_per_draw_metrics.csv")

def draw(f,opt,report):
    sums,draws=[S.records(opt.data/DIR/n) for n in NAMES]
    check(len(sums)==8 and len(draws)==2500,"Coverage")
    axes=[axis(f,x,14.5,46,63,k) for x,k in zip([13.3,74.2,135.1],"abc")]
    a,b,c=axes
    for ax,x,k in zip(axes,[1.5,62.4,123.3],"abc"):
        letter(ax,x,4,k)
    for ax in a,b:
        ax.set_ylim(0,.5)
        ax.set_yticks(np.arange(6)*.1)
        fmt_decimal(ax)
        ax.set_ylabel("Optical efficiency (AOD month per Tg S)")
    a.set_xlim(-.48,2.48)
    a.set_xticks([0,1,2],["Global","30–90°N","30–90°S"])
    a.tick_params(axis="x",length=0,pad=4)
    eventkey(f,13.5,4,"536")
    eventkey(f,32,4,"540")
    text(f,12.7,8.6,"5–95%    |    Median ratio 536/540",6.15,color=gray)
    for x,label,fill in [(74.2,"30–90°N",True),(95,"Global",False)]:
        symbol(f,x,4,"o",ink,None if fill else "white")
        text(f,x+2.6,4,label)
    text(f,73.4,8.6,"Marker area proportional to weight",6.2,color=gray)
    eventkey(f,136,4,"536")
    eventkey(f,154.5,4,"540")
    key(f,135,8.6,6,gray,.65,(0,(3,2)))
    text(f,143,8.6,"Equal integrals (1:1)",6.2,color=gray)
    asym=axis(f,48.1,19.9,10.4,17.7,"asymmetry")
    asym.set(xlim=(-.55,1.55),ylim=(-1,1),xticks=[],yticks=[-1,0,1])
    asym.spines.bottom.set_visible(False)
    asym.tick_params(length=1.5,pad=1.5,labelsize=5.6)
    asym.axhline(0,color=light,lw=.55)
    centered(f,51.5,16.4,"Asymmetry",6.05,True)
    b.set(xlim=(15,42),xticks=[15,20,25,30,35,40],xlabel="Sulfur injection (Tg S)")
    c.set(xlim=(0,8),ylim=(0,14),xticks=[0,2,4,6,8],yticks=np.arange(8)*2,
          xlabel="30–90°S integral (AOD month)",ylabel="30–90°N integral (AOD month)")
    c.plot([0,8],[0,8],lw=.65,ls=(0,(3,2)),color=gray)
    metrics=["eta_GLOBAL","eta_NHET","eta_SHET","hemispheric_asymmetry_index"]
    vals=[]
    for j,(sc,ev) in enumerate(zip(scens,events)):
        qs=[triple(choice(sums,scenario_id=sc,metric=k)) for k in metrics]
        vals.append([q[1] for q in qs])
        for x,q in enumerate(qs[:3]):
            check(0<=q[0] and q[2]<=.5,"Interval outside plot")
            points(a,x+(-.145 if j==0 else .145),q,ev,ms=3.55,caps=2.9)
        check(-1<=qs[3][0] and qs[3][2]<=1,"Asymmetry clipping")
        points(asym,j,qs[3],ev,ms=3.35,caps=1.6)
        sample=[r for r in draws if r["scenario_id"]==sc]
        def col(k):
            return np.array([float(r[k]) for r in sample])
        v,w,x,y=map(col,["VSSI_TgS","weight_corrected","I_SHET","I_NHET"])
        check(len(w)==250 and np.all(w>0) and abs(w.sum()-1)<1e-8,"Weights")
        check(15<v.min() and v.max()<42 and 0<x.min() and x.max()<8 and 0<y.min() and y.max()<14,"Scatter clipping")
        area=1050*w*(4/np.pi if j==0 else 1)
        for k,fill in [("eta_NHET",True),("eta_GLOBAL",False)]:
            z=col(k)
            check(0<z.min() and z.max()<.5,"Outside plot")
            b.scatter(v,z,s=area,marker=M[ev],edgecolors=CO[ev],facecolors=CO[ev] if fill else "white",lw=.32)
        c.scatter(x,y,s=area,marker=M[ev],color=CO[ev],lw=0)
        report[sc]=dict(medians=dict(zip(metrics,vals[-1])),n=len(w),weight_sum=w.sum(),area_pt2=1050,
                       ranges={k:[col(k).min(),col(k).max()] for k in ["VSSI_TgS","eta_GLOBAL","eta_NHET","I_SHET","I_NHET"]})
    check(np.allclose(np.array(vals)[:,[0,1,3]],[[.183738,.464517,.755566],[.204449,.213814,.0707731]],atol=1e-6),"Medians")
    ratios=np.array(vals[0][:2])/np.array(vals[1][:2])
    check(np.allclose(ratios.round(2),[.90,2.17]),"Median ratios")
    report["ratio_of_medians_536_540"]=ratios
    for x,y,r in [(0,.251,ratios[0]),(1,.343,ratios[1])]:
        note(a,x,y,f"{r:.2f}×",b=True,fs=6.85)
    note(b,22,.411,"536 CE",b=True,color=deep["536"])
    note(b,35,.266,"540 CE",b=True,color=deep["540"])
    note(c,2.49,11.4,"536 CE",ha="left",b=True,color=deep["536"])
    note(c,6.45,9.12,"540 CE",b=True,color=deep["540"])
    return dict(axes=axes,letters="abc",rows=[list("abc")])
