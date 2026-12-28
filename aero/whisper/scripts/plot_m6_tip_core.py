"""Plot recorded port contrasts and the fixed-skin response, without shifting any tap."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit_m6_scanner import read


def plot(folder, image):
    pairs = read(folder/"scanner-splits.csv")
    curves = read(folder/"registration"/"windows.csv")
    taps = read(folder/"taps.csv")
    runs = [r["variant"] for r in read(folder/"summary.csv")]
    if runs != ["cad-series-tip-matched", "cad-series-tip-core-matched"] or len(pairs) != 6:
        raise ValueError("Use the matched outboard volume comparison and all printed controls")
    ink, teal, orange, grey = "#173753", "#006d66", "#ad4220", "#5c7388"
    fig = plt.figure(figsize=(12, 7.5), facecolor="white")
    fig.text(.064, .92, "ONERA M6    /    Outboard volume refinement", size=20, color=ink, weight="bold")
    fig.text(.064, .866, "Same surface and 23 wall layers    •    Test 2308    •    1,201 iterations per grid",
             size=12, color=ink)
    grid = fig.add_gridspec(2, 2, width_ratios=[.75, 1], height_ratios=[1.45, 1], left=.155,
                            right=.96, top=.74, bottom=.18, hspace=.57, wspace=.47)
    contrast, pressure, response = [fig.add_subplot(i) for i in (grid[:, 0], grid[0, 1], grid[1, 1])]
    for panel in (contrast, pressure, response):
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, labelsize=10, colors=ink)
        panel.grid(axis="x" if panel == contrast else "y", color="#dee5eb")
        panel.set_axisbelow(True)
    contrast.set_title("Printed pressure differences", loc="left", color=ink, size=12, weight="bold", pad=16)
    labels = []
    for i, row in enumerate(pairs):
        y = 5-i
        color = orange if i < 3 else teal
        lo, mid, hi = (float(row[k]) for k in ("minimum", "median", "maximum"))
        contrast.plot([lo, hi], [y, y], lw=3, color=color, alpha=.45, solid_capstyle="round")
        contrast.scatter([mid], [y], color=color, s=65, zorder=3)
        contrast.text(hi+.019, y, f"{mid:.4f}".rstrip("0"), color=color, va="center", size=10)
        labels.append(f"Sec. {row['section']}    {row['first']}–{row['second']}\n{row['readable']} pairs")
    contrast.set(xlim=(-.012, .71), ylim=(-.44, 5.5), yticks=range(5, -1, -1),
                 yticklabels=labels, xticks=[0, .2, .4, .6])
    contrast.set_xlabel("Absolute difference in Cp", color=ink, labelpad=11)
    pressure.set_title("Upper surface at 99% span", loc="left", color=ink, size=12, weight="bold", pad=16)
    x, cp = [], []
    for run in runs:
        rows = [r for r in curves if float(r["eta"]) == .99 and r["variant"] == run]
        x.append(np.array([float(r["x"]) for r in rows]))
        cp.append(np.array([float(r["SU2"]) for r in rows]))
    if len(x[0]) != 121 or not np.allclose(*x, rtol=0, atol=1e-12):
        raise ValueError("Need identical sample locations")
    pressure.plot(x[0], cp[0], lw=4, color=grey, label="Control")
    pressure.plot(x[1], cp[1], lw=2, color=teal, ls="--", label="Refined core")
    shown = [r for r in taps if r["variant"] == runs[0] and float(r["eta"]) == .99
             and r["side"] == "upper" and r["tap"] in ("37", "36", "35")]
    for i, row in enumerate(shown):
        coord = (float(row["x_over_c"]), float(row["experiment"]))
        pressure.scatter(*coord, s=50, color=orange, zorder=3, label=None if i else "Tunnel")
        pressure.annotate("#"+row["tap"], coord, xytext=(6, 6), textcoords="offset points",
                          size=10, color=orange)
    pressure.set_ylim(-.1, -1.12)
    pressure.set_ylabel("Cp", color=ink, rotation=0, labelpad=12)
    pressure.legend(frameon=False, loc="upper right", fontsize=9, handlelength=2)
    response.set_title("Change in Cp from volume refinement", loc="left", size=11, color=ink, weight="bold")
    response.axhline(0, lw=1, color=grey)
    response.plot(x[0], cp[1]-cp[0], color=teal, lw=2)
    response.set_xlabel("Chord fraction  x/c", color=ink, labelpad=9)
    for panel in (pressure, response):
        panel.set_xlim(.12, .26)
        panel.axvline(.17991, color=orange, ls=":", lw=1.2, alpha=.8)
    fig.text(.065, .063, "AGARD tables B1-2 to B1-31    •    Dots show medians, lines show ranges across readable pairs.",
             color=grey, size=10)
    fig.savefig(image, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    plot(args.folder, args.image)
