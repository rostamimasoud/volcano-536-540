from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paper1_figure_tools import *

D="FigS2_prior_posterior_correction"
F="Fig2_deposition_sulfur"
branches=["536_RAW_TF2","540_TF1"]
files={D:["vssi_marginal_densities.csv","rraw_prior_densities.csv"]+[f"joint_density_{b}_as_coded.csv" for b in branches]+["joint_density_credible_levels.csv"],
       F:[f"joint_density_{b}_corrected.csv" for b in branches]}
def logx(ax,limits,loc):
    check(min(limits)>0,"Positive log axis")
    ax.set_xscale("log")
    ax.set_xticks(loc,[str(v) for v in loc])
    ax.xaxis.set_minor_locator(ticker.NullLocator())
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.set_xlim(*limits)
def draw(f,opt,report):
    path=opt.data
    v,r,levels=[S.records(path/D/files[D][i]) for i in [0,1,4]]
    a=axis(f,14,9.4,72,14,"a")
    p=axis(f,14,28,72,15,"marginal")
    b=axis(f,108,9.4,72,33.6,"b")
    cs=[axis(f,x,65.5,72,33.6,k) for x,k in zip([14,108],"cd")]
    for ax,x,y,k in zip([a,b,*cs],[1.3,95.3]*2,[3.5]*2+[59.5]*2,"abcd"):letter(ax,x,y,k)
    for x in (14,108):
        key(f,x,3.5,6,ink,.9)
        text(f,x+8,3.5,"Intended",6.4,"bold")
        key(f,x+24,3.5,6,gray,.8,"--")
        text(f,x+32,3.5,"As coded",6.4,"bold")
    def vec(records,name):
        return np.array([float(t[name]) for t in records])
    for j,(ax,records) in enumerate([(a,v),(b,r)]):
        x=vec(records,["VSSI_TgS","R_raw"][j])
        check(np.all(np.diff(x)>0) and np.all(x>0),"Grid")
        logx(ax,*[([.5,60],[.5,1,2,5,10,20,40,60]),([.01,200],[.01,.1,1,10,100,200])][j])
        maxy=[.52,8.25][j]
        ax.set_ylim(0,maxy)
        ax.set_yticks([0,.25,.5] if not j else [0,2,4,6,8])
        ax.set_ylabel(["Prior\n(per Tg S)","Prior density per unit ratio"][j],fontsize=6.3)
        for s,k in enumerate(["prior_intended","prior_as_coded"]):
            y=vec(records,k)
            check(y.min()>=0 and y.max()<=maxy,"Prior clipping")
            report[["V_","R_"][j]+k]=dict(max_visible_density=y.max(),median_from_report_p5=[[10,1.05],[1,.105]][j][s])
            ax.plot(x,y,color=[ink,gray][s],lw=[.93,.8][s],ls=["-","--"][s])
        fmt_decimal(ax)
    a.tick_params(axis="x",labelbottom=False)
    b.set_xlabel("Raw deposition ratio")
    text(f,43.5,12,"Median (Tg S)",6.2,"bold")
    text(f,43.5,16.6,"Intended 10     As coded 1.05",6.1)
    text(f,137,14,"Median ratio",6.2,"bold")
    text(f,137,18.6,"Intended 1     As coded 0.105",6.1)
    logx(p,[.5,60],[.5,1,2,5,10,20,40,60])
    p.set(xlabel="Injected sulfur (Tg S)",ylim=(0,.26),yticks=[0,.12,.24])
    p.set_ylabel("Posterior\n(per Tg S)",fontsize=6.3)
    fmt_decimal(p)
    for j,(ev,branch) in enumerate(zip(events,branches)):
        for l,suffix in enumerate(["mcmc_archived","quadrature_corrected","quadrature_as_coded"]):
            y=vec(v,branch+"_"+suffix)
            check(y.min()>=0 and y.max()<.26,"Marginal")
            p.plot(vec(v,"VSSI_TgS"),y,color=[light,CO[ev],ink][l],lw=[.75,.93,.61][l],ls=["-","-",(0,(1.1,1.3))][l],
                   drawstyle="steps-mid" if l==0 else "default")
    for j,(lab,co,ls) in enumerate([("MCMC",light,"-"),("As coded",ink,(0,(1,1.4))),("Corrected",CO["536"],"-")]):
        key(f,18,30.3+4.3*j,5,co,.8,ls)
        if j==2:key(f,20.5,30.3+4.3*j,2.5,CO["540"],.85)
        text(f,25,30.3+4.3*j,lab,5.85)
    note(p,15.3,.214,"536",6.0,b=True,color=deep["536"])
    note(p,47,.214,"540",6.0,b=True,color=deep["540"])
    for j,(ev,branch,ax) in enumerate(zip(events,branches,cs)):
        x=[14,108][j]
        eventkey(f,x,59.5,ev,ev+[" CE, TF2"," CE, TF1"][j])
        for l,mode in enumerate(["corrected","as_coded"]):
            folder=[F,D][l]
            ref=choice(levels,branch=branch,prior_implementation=mode)
            thresholds=[float(ref["density_level_"+t+"pct"]) for t in ("95","68")]
            with (path/folder/f"joint_density_{branch}_{mode}.csv").open(encoding="utf-8-sig") as stream:
                h,*rows=csv.reader(stream)
            mass=np.array(h[1:],float)
            rr=np.array([r[0] for r in rows],float)
            z=np.array([r[1:] for r in rows],float).T
            check(np.all(np.diff(rr)>0) and rr.min()>0 and np.all(np.diff(mass)>0) and z.min()>=0,"Joint axes")
            if l==0:
                refx,refy=rr,mass
                ax.contourf(rr,mass,z,levels=np.r_[thresholds[0],np.linspace(thresholds[1],z.max(),7)],
                      colors=[tint(CO[ev],t) for t in (.08,.15,.19,.23,.27,.31,.35)],antialiased=False)
            else:check(np.array_equal(rr,refx) and np.array_equal(mass,refy),"Joint grid")
            iso=ax.contour(rr,mass,z,levels=thresholds,linewidths=[.5,.98],colors=[CO[ev] if not l else ink],
                     linestyles=["solid" if not l else (0,(3,2))])
            check(all(len(poly)==1 and np.allclose(poly[0][0],poly[0][-1]) for poly in iso.allsegs),"Open contour")
            report[branch+"_"+mode]=dict(levels95_68=thresholds,closed=True,shape=z.shape)
        logx(ax,*[([2,60],[2,3,5,10,20,30,60]),([1.3,2.9],[1.3,1.5,1.8,2,2.4,2.9])][j])
        ax.set(ylim=[(16,32),(29,41)][j],yticks=[[16,20,24,28,32],[29,32,35,38,41]][j],
               ylabel="Injected sulfur (Tg S)",xlabel="Raw deposition ratio")
        if j==0:
            for i,(s,co,ls) in enumerate([("Corrected",CO[ev],"-"),("As coded",ink,"--")]):
                key(f,x+27+i*24,59.5,6,co,.85,ls)
                if i==0:key(f,x+30,59.5,3,CO["540"],.85)
                text(f,x+35+i*24,59.5,s,6.1)
        else:
            for i,t in enumerate(["68%","95%"]):
                key(f,x+30+i*20,59.5,6,ink,[.98,.5][i])
                text(f,x+38+i*20,59.5,t,6.1)
    return dict(axes=[a,p,b,*cs],letters="abcd",rows=[list("cd")],cols=[list("bd")])
