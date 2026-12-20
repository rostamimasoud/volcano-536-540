from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paper1_figure_tools import *

from matplotlib.collections import PolyCollection
from matplotlib.transforms import Affine2D
from matplotlib.cm import ScalarMappable
D="FigS5_3D_SAOD_surface"
NAMES=[f"fig3ab_saod550_lat_time_{e}.csv" for e in events]
def draw(f,opt,report):
    # Axonometric camera in millimetres. x toward viewer, y away. All cells are rendered.
    # Parallel rays and a detached floor separate the plan view from the surface.
    def proj(x,y,h=0,floor=False):
        u=x/36
        v=(y+90)/180
        return np.array([8+43*u+21*v,15.7-7*u+11.5*v+(0 if floor else 19.7+23*h/.7)])
    levels=np.arange(15)*.05
    cmap=palette(levels)
    norm=colors.BoundaryNorm(levels,cmap.N,clip=True)
    scale=ScalarMappable(norm=norm,cmap=cmap)
    axes=[]
    for i,ev in enumerate(events):
        left=[.6,81.9][i]
        ax=axis(f,left,7,80,72,"ab"[i])
        axes.append(ax)
        ax.set(xlim=(0,80),ylim=(0,72))
        ax.set_axis_off()
        letter(ax,left+1.05,4,"ab"[i])
        eventkey(f,left+9,4,ev)
        text(f,left+26,4,"Draw 125",6.25,color=gray)
        x,y,z=grid(opt.data/D/NAMES[i])
        check(z.shape==(36,37) and 0<=z.min() and z.max()<=.70 and abs(z.max()-[.685467,.411879][i])<1e-6,"3D field")
        trans=Affine2D.from_values(43/36,-7/36,21/180,11.5/180,18.5,21.45)
        xx,yy=np.meshgrid(x,y)
        check(np.allclose(trans.transform(np.c_[xx.ravel(),yy.ravel()]),proj(xx,yy,floor=True).reshape(2,-1).T),"Base projection")
        cf=ax.contourf(x,y,z,levels=levels,cmap=cmap,transform=trans+ax.transData,antialiased=False,zorder=1)
        cf.set_rasterized(True)
        for h in [0,.2,.4,.6,.7]:
            x0,y0=proj(0,-90,h)
            ax.plot(*np.array([proj(0,-90,h),proj(0,90,h),proj(36,90,h)]).T,lw=.4,color=light,zorder=2)
            ax.plot([x0-.7,x0],[y0,y0],lw=.5,color=ink)
            note(ax,x0-1.2,y0,f"{h:g}",6.0,"right")
        ax.plot(*np.array([proj(0,-90,0),proj(0,-90,.7)]).T,lw=.5,color=ink)
        # Painter order follows the two monotone axes, from low x / high y to high x / low y.
        surface=proj(xx,yy,z).transpose(1,2,0)
        polygons=[]
        face=[]
        for j in range(len(y)-2,-1,-1):
            for m in range(len(x)-1):
                polygons.append(surface[[j,j,j+1,j+1],[m,m+1,m+1,m]])
                # Per-face colour only. The four original vertex heights remain unchanged.
                face.append(cmap(norm(float(z[j:j+2,m:m+2].mean()))))
        check(len(polygons)==1260,"Surface resolution")
        artist=PolyCollection(polygons,facecolors=face,edgecolors=(.12,.18,.22,.34),linewidths=.25,
              antialiased=True,zorder=3,rasterized=True)
        ax.add_collection(artist)
        for xs,ys in [([0,36],[-90,-90]),([36,36],[-90,90])]:
            ax.plot(*np.array([proj(a,b,floor=True) for a,b in zip(xs,ys)]).T,color=ink,lw=.5,zorder=4)
        for t in range(0,37,6):
            px,py=proj(t,-90,floor=True)
            ax.plot([px,px-.63],[py,py-.45],color=ink,lw=.5)
            note(ax,px-1.85 if t==36 else px-1,py-3.55 if t==36 else py-2.7,str(t),6.1)
        for t in [-90,-45,0,45,90]:
            px,py=proj(36,t,floor=True)
            ax.plot([px,px+.76],[py,py-.16],color=ink,lw=.5)
            note(ax,px+1.62,py-.6 if t==-90 else py-1.18,"0°" if not t else str(abs(t))+"°"+("S" if t<0 else "N"),6.0,"left")
        note(ax,28,4.45,"Archived month",6.5,rotation=-9.25)
        note(ax,69,6.8,"Latitude",6.5,rotation=28.71)
        from shapely.geometry import Polygon,box
        footprint=Polygon([ax.transData.transform(proj(t,lat,floor=True)) for t,lat in [(0,-90),(36,-90),(36,90),(0,90)]])
        distances=[]
        for txt in ax.texts:
            bounds=txt.get_window_extent(f.canvas.get_renderer()).extents
            distances.append(footprint.distance(box(*bounds))*25.4/f.dpi)
        check(min(distances)>.1,"Footprint near text")
        report[ev]=dict(min_text_floor_gap_mm=min(distances),vertices=z.size,quadrilaterals=len(face),peak=z.max(),projection="parallel",grid=z.shape,
                        z_range=[0,.7],floor_offset_mm=19.7,cell_colour="mean of four vertices for display")
    bar(f,165,16.5,3.3,43,scale,np.arange(8)*.1,"SAOD at 550 nm",".1f")
    return dict(axes=axes,letters="ab",rows=[["a","b"]])
