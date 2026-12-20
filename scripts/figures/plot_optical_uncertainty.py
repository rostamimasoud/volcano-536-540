from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from figure_tools import *

from plot_optical_fields import annotate
D="FigS3_ensemble_spread"
files={D:[f"saod550_lat_time_{s}_{k}_corrected.csv" for s in scens for k in ("median","q05","q95")]}
def draw(f,opt,report):
    report["hash_plot_optical_fields"]=S.sha(HERE/"plot_optical_fields.py")
    left=[12,94]
    axes=[axis(f,left[j%2],[8,55.8][j//2],65,33.5,k) for j,k in enumerate("abcd")]
    for j,ev in enumerate(events):
        g=[grid(opt.data/D/n) for n in files[D][j*3:j*3+3]]
        x,y,z=g[0]
        check(all(np.array_equal(a,x) and np.array_equal(b,y) for a,b,c in g),"Coordinates")
        lo,hi=g[1][2],g[2][2]
        check((lo<=z).all() and (z<=hi).all() and z.shape==(36,37),"Quantile order")
        diff=hi-lo
        check(abs(diff.max()-[.135899,.046013][j])<1e-6,"Spread")
        report[ev]=dict(peak_median=z.max(),peak_width=diff.max(),coordinates_equal=True,q95_max=hi.max())
        for i,val in enumerate([z,diff]):
            ax=axes[j+2*i]
            top=[3.65,51.4][i]
            letter(ax,left[j]-10.9,top,"abcd"[j+2*i])
            eventkey(f,left[j],top,ev)
            text(f,left[j]+16.8,top,["Weighted median","95th minus 5th percentile"][i],6.25,color=gray)
            cs=field(ax,x,y,val,np.arange(15)*[.05,.01][i],[[.1,.3,.5],[.02,.06,.1]][i])
            cs.set_rasterized(True)
            latitude(ax)
            months(ax)
            ax.set_xlabel("Archived month" if i else "")
            ax.axhline(30,color="white",lw=.5,ls=(0,(4,3)))
            coords=[[[(.1,(28,50)),(.3,(20,58)),(.5,(11,48))],[(.1,(5,-60)),(.3,(21,59))]],
                    [[(.02,(29,49)),(.06,(22,60)),(.1,(10,48))],[(.02,(10,-60))]]][i][j]
            annotate(ax,coords)
            if j:
                bar(f,164,[8,55.8][i],3.4,33.5,cs,np.arange(8)*[.1,.02][i],
                    ["SAOD at 550 nm","SAOD interval width"][i],[".1f",".2f"][i])
    return dict(axes=axes,letters="abcd",rows=[list("ab"),list("cd")],cols=[list("ac"),list("bd")])
