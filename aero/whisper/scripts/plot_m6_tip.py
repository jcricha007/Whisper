"""Render the printed station pairs and two unmodified Test 2308 pressure cuts."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def render(root, output):
    pairs = read(root/"station5-matrix.csv")
    taps = read(root/"taps.csv")
    curves = read(root/"registration/windows.csv")
    runs = [r["variant"] for r in read(root/"summary.csv")]
    if runs != ["cad-series-interior2-matched", "cad-series-tip-matched"] or len(pairs) != 30:
        raise ValueError("Use the matched parent and tip study with the full printed record")
    ink, teal, grey, red = "#15334a", "#00766a", "#64748b", "#b94423"
    fig = plt.figure(figsize=(12, 8))
    grid = fig.add_gridspec(2, 2, height_ratios=[.68, 1], left=.085, right=.96,
                            top=.815, bottom=.139, hspace=.7, wspace=.23)
    history, nose, tip = (fig.add_subplot(p) for p in (grid[0, :], grid[1, 0], grid[1, 1]))
    fig.text(.065, .92, "ONERA M6    /    Outboard pressure measurements", color=ink,
             size=20, weight="bold")
    fig.text(.065, .875, "AGARD AR-138    •    Test 2308 for both SU2 runs    •    1,201 iterations each",
             color=ink, size=12)
    for ax in (history, nose, tip):
        ax.spines[["top", "right", "bottom", "left"]].set_visible(False)
        ax.tick_params(length=0, colors=ink, labelsize=9, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe2e9")
    history.set_title("Absolute Cp difference between taps 45 and 44, in printed table order",
                      loc="left", color=ink, size=12, weight="bold")
    for station, color, label in ((6, grey, "Station 6"), (5, red, "Station 5")):
        gaps = [abs(float(r[f"s{station}_cp45"])-float(r[f"s{station}_cp44"]))
                if r[f"s{station}_cp45"] else np.nan for r in pairs]
        history.scatter(range(30), gaps, color=color, s=28, label=label)
    history.set_xticks(range(30), [p["test"] for p in pairs], rotation=45, ha="right")
    history.set_ylim(-.036, .6)
    history.set_xlim(-.6, 29.6)
    history.annotate("2311 indistinct", xy=(3, 0), xytext=(4.2, .127),
                     arrowprops=dict(arrowstyle="-", color=grey), fontsize=9, color=ink)
    history.legend(loc="lower right", bbox_to_anchor=(1, .10), frameon=False, ncol=2, fontsize=9)
    for ax, eta, title, bounds in ((nose, .9, "90% span   /   Leading edge", (.00025, .0108)),
                                   (tip, .99, "99% span   /   Shock region", (.125, .239))):
        ax.set_title(title, loc="left", color=ink, weight="bold", size=12, pad=10)
        for name, color, style, label in zip(runs, (grey, teal), ("--", "-"),
                                             ("Parent grid", "Tip refinement"), strict=True):
            rows = [r for r in curves if r["variant"] == name and float(r["eta"]) == eta]
            if len(rows) != 121:
                raise ValueError("Missing pressure window")
            if name == runs[0]:
                refs = np.array([[float(r[k]) for k in ("CFL3D", "FUN3D", "USM3D")] for r in rows])
                ax.fill_between([float(r["x"]) for r in rows], refs.min(axis=1), refs.max(axis=1),
                                color="#c5d9f2", label="Three reference codes", zorder=.5)
            ax.plot([float(r["x"]) for r in rows], [float(r["SU2"]) for r in rows],
                    color=color, lw=2.3, ls=style, label=label, zorder=2 if style == "--" else 1)
        for i, row in enumerate(r for r in taps if r["variant"] == runs[0] and float(r["eta"]) == eta
                                and r["side"] == "upper" and bounds[0] < float(r["x_over_c"]) < bounds[1]):
            x, cp = float(row["x_over_c"]), float(row["experiment"])
            ax.scatter([x], [cp], s=60, color=red, edgecolors="white", zorder=3,
                       label=None if i else "Tunnel taps")
            ax.annotate("#"+row["tap"], (x, cp), xytext=(7, 8), textcoords="offset points",
                        color=red, weight="bold", fontsize=9)
        ax.set_xlim(*bounds)
        ax.set_ylim((.85, -.7) if eta == .9 else (-.09, -1.09))
        ax.set_ylabel("Cp", rotation=0, labelpad=14, color=ink)
        ax.set_xlabel("Chord fraction  x/c", color=ink)
    handles, labels = nose.get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, bbox_to_anchor=(.5, .012))
    fig.savefig(output, dpi=145, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.root, args.output)
