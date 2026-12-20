"""Shared style for the Paper 1 review figures. Dimensions are millimetres."""
from pathlib import Path
import importlib.util
import hashlib
import csv

import matplotlib as mpl
mpl.use("Agg")
from matplotlib import font_manager
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.lines import Line2D

MM = 25.4
COLOUR = {"536": "#C0703A", "540": "#1F4E6E"}
MARKER = {"536": "o", "540": "s"}
LINE = {"536": "-", "540": "--"}
INK = "#20262A"
NEUTRAL = "#495057"


def check(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def records(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def validate_inputs(folder, names):
    manifest = folder / "00_DATA_LIST.csv"
    old = sha(manifest)
    index = records(manifest)
    checked = {}
    for name in names:
        item, = [s for s in index if s["file"] == name]
        p = folder / name
        check(p.resolve().parent == folder.resolve(), "Input outside data folder")
        digest = sha(p)
        check(p.stat().st_size == int(item["bytes"]) and digest == item["sha256"].lower(),
              f"Input mismatch: {name}")
        checked[name] = digest
    check(sha(manifest) == old, "Input manifest changed")
    return {"00_DATA_LIST.csv": old, **checked}


def load_file(path):
    spec = importlib.util.spec_from_file_location(Path(path).stem, path)
    if not spec or not spec.loader:
        raise ImportError(path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def canvas(w, h):
    check(w in (89, 183) and 0 < h <= 170, "Unexpected figure dimensions")
    for weight in ("normal", "bold"):
        font_manager.findfont(font_manager.FontProperties(family="Arial", weight=weight),
                              fallback_to_default=False)
    mpl.rcParams.update({
        "font.family": "Arial", "font.size": 6.5,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "pdf.use14corefonts": False, "text.usetex": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "text.color": INK,
        "axes.labelcolor": INK, "axes.edgecolor": INK, "axes.linewidth": 0.5,
        "axes.labelsize": 7, "axes.grid": False, "axes.labelpad": 3.0,
        "axes.spines.right": False, "axes.spines.top": False, "axes.unicode_minus": True,
        "xtick.labelsize": 6.25, "ytick.labelsize": 6.25, "xtick.color": INK, "ytick.color": INK,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "xtick.major.size": 2.3, "ytick.major.size": 2.3,
        "xtick.major.pad": 2.2, "ytick.major.pad": 2.2,
        "lines.linewidth": 0.75, "lines.solid_capstyle": "round",
        "legend.frameon": False, "legend.fontsize": 6.25, "path.simplify": False,
        "savefig.bbox": None, "savefig.facecolor": "white",
        "figure.autolayout": False, "figure.constrained_layout.use": False,
    })
    fig = Figure(figsize=(w / MM, h / MM), dpi=200)
    FigureCanvasAgg(fig)
    fig.mm = (w, h)
    return fig


def axes(fig, left, top, width, height, key):
    w, h = fig.mm
    return fig.add_axes([left / w, (h-top-height) / h, width / w, height / h], label=key)


def text(fig, x, y, s, size=6.5, weight="normal", ha="left", **opts):
    w, h = fig.mm
    return fig.text(x / w, 1-y / h, s, fontsize=size, fontweight=weight, va="center", ha=ha, **opts)


def letter(ax, x, y, s):
    w, h = ax.figure.mm
    box = ax.get_position()
    return ax.text((x/w-box.x0)/box.width, (1-y/h-box.y0)/box.height, s,
                   transform=ax.transAxes, va="center", ha="left", fontweight="bold",
                   fontsize=8, clip_on=False)


def keyline(fig, x, y, length, color=INK, width=0.7, ls="-", marker=None, face=None):
    w, h = fig.mm
    fig.add_artist(Line2D([x/w, (x+length)/w], [1-y/h]*2, color=color, lw=width,
                          ls=ls, marker=marker, markerfacecolor=face or color, markersize=3.0, markeredgewidth=0.55,
                          transform=fig.transFigure))
