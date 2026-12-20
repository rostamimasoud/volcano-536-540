"""Render one selected figure, or all, from archived plot data only."""
from pathlib import Path
import sys, importlib, argparse, hashlib, json, csv
ROOT=Path(__file__).resolve().parents[1]
LIB=ROOT/"scripts"/"figures"
sys.path.insert(0,str(LIB))
import paper1_figure_tools as T
S=T.S

def rows(p):
    with p.open(encoding="utf-8-sig",newline="") as f:
        return list(csv.DictReader(f))

def materialize(folder,key):
    # Recreate only the input layout for this panel set, validating the canonical bytes.
    groups={}
    for r in rows(ROOT/"figures"/("Fig"+key)/"inputs.csv"):
        src=(ROOT/r["repository_file"]).resolve()
        if not src.is_relative_to(ROOT/"data") or S.sha(src)!=r["sha256"]:
            raise ValueError("Check dataset "+r["id"])
        sub=folder/r["expected_directory"]
        dest=sub/r["expected_file"]
        if not dest.resolve().is_relative_to(folder.resolve()):raise ValueError("Unsafe input layout")
        sub.mkdir(parents=True,exist_ok=True)
        with dest.open("xb") as target: target.write(src.read_bytes())
        groups.setdefault(sub,[]).append((dest.name,dest.stat().st_size,S.sha(dest)))
    for sub,values in groups.items():
        with (sub/"00_DATA_LIST.csv").open("x",encoding="utf8",newline="") as f:
            w=csv.writer(f)
            w.writerow(["file","bytes","sha256"])
            w.writerows(values)

def render(key,meta,build,cache):
    sub=build/("Fig"+key)
    sub.mkdir()
    inp=sub/"inputs"
    materialize(inp,key)
    m=importlib.import_module("plot_fig"+key)
    if key=="2":
        f,_=m.assemble("B",m.old.load(inp/"Fig2_deposition_sulfur"))
    else:
        f=S.canvas(meta["width_mm"],meta["height_mm"])
        f.set_dpi(210)
        S.mpl.rcParams.update({"font.family":"Arial","svg.fonttype":"none","pdf.fonttype":42,
            "svg.hashsalt":"volcano-536-540","lines.linewidth":0.7,"axes.labelsize":6.8,
            "axes.labelpad":3.1,"axes.titlepad":2,"axes.formatter.useoffset":False})
        m.draw(f,argparse.Namespace(data=inp,map_cache=cache),{})
    f.canvas.draw()
    f.savefig(sub/"figure.pdf",format="pdf",dpi=meta["dpi"],metadata={"CreationDate":None,"ModDate":None})
    f.savefig(sub/"figure.png",format="png",dpi=meta["dpi"])
    return sub

def pdf_signature(path):
    """Page geometry and RGB digest at the review resolution."""
    from pypdfium2 import PdfDocument
    with PdfDocument(path) as doc:
        if len(doc) != 1:
            raise ValueError("A figure must be one page")
        page = doc[0]
        try:
            bitmap = page.render(scale=160/72)
            try:
                image = bitmap.to_pil().convert("RGB")
                return (page.get_size(), image.size, hashlib.sha256(image.tobytes()).hexdigest())
            finally:
                bitmap.close()
        finally:
            page.close()

def main():
    p=argparse.ArgumentParser(description=__doc__)
    registry=json.loads((ROOT/"catalog"/"figures.json").read_text(encoding="utf8"))
    p.add_argument("figure",choices=[*registry,"all"])
    p.add_argument("--output",type=Path,required=True,help="New directory only")
    p.add_argument("--map-cache",type=Path,help="Folder containing ne_50m_land.shp, .shx and .dbf")
    a=p.parse_args()
    keys=list(registry) if a.figure=="all" else [a.figure]
    if "1" in keys:
        for suffix,h in registry["1"]["land"].items():
            if not a.map_cache or not (a.map_cache/suffix).is_file() or S.sha(a.map_cache/suffix)!=h:
                p.error("Fig. 1 needs the matching offline Natural Earth 50m land files. See docs/reproduction.md")
    a.output.mkdir(parents=True,exist_ok=False)
    from PIL import Image
    results={}
    for k in keys:
        sub=render(k,registry[k],a.output,a.map_cache)
        ref=ROOT/"figures"/("Fig"+k)
        with Image.open(sub/"figure.png") as x,Image.open(ref/"figure.png") as y:
            same=x.size==y.size and x.convert("RGB").tobytes()==y.convert("RGB").tobytes()
        pdf = pdf_signature(sub/"figure.pdf") == pdf_signature(ref/"figure.pdf")
        results[k]={"same_png_rgb":same,"same_pdf_rgb_160dpi":pdf}
        print(k,results[k],flush=True)
        import gc
        gc.collect()
    with (a.output/"comparison.json").open("x") as f:json.dump(results,f,indent=2)
    if not all(all(r.values()) for r in results.values()):sys.exit("Inspect rendering differences and font versions.")

if __name__=="__main__":
    main()
