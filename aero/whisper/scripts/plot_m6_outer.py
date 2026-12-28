"""Plot the observed outboard taps with the pressure drag decomposition from the audit."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CASES = {"cad-edges-matched": "Swept edges",
         "cad-outer-matched": "Outer wing",
         "cad-outer-recovery-trailing-wake-matched": "Combined",
         "cad-outer-cap-matched": "Rounded tip"}
COLORS = ("#6b7990", "#008579", "#bd511e", "#6047af")


def render(folder, target):
    def read(name):
        with (folder/(name+".csv")).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    def chord(case):
        return {(float(r["start"]), float(r["stop"] or 1)): float(r["pressure_cd"])
                for r in regions if r["variant"] == case and r["partition"] == "chord"}

    regions = read("regions")
    taps = read("taps")
    reference = chord("clean-extended")
    fig = plt.figure(figsize=(12, 8.3), facecolor="white")
    grid = fig.add_gridspec(2, 3, left=.077, right=.973, top=.80, bottom=.087,
                            height_ratios=(1., .95), hspace=.65, wspace=.22)
    fig.text(.077, .945, "ONERA M6   /   Outer-wing pressure and drag",
             fontsize=21, color="#16334b", weight="bold")
    fig.text(.077, .90, "Test 2308    •    Upper-surface tap samples    •    Lines connect sampled values",
             fontsize=11, color="#425d74")
    for i, (eta, window, location) in enumerate(((.90, (0., .013), .00184),
                                                 (.96, (.07, .30), .17999),
                                                 (.99, (.07, .30), .17991))):
        ax = fig.add_subplot(grid[0, i])
        for name, color in zip(CASES, COLORS):
            rows = [r for r in taps if r["variant"] == name and float(r["eta"]) == eta
                    and r["side"] == "upper" and window[0] <= float(r["x_over_c"]) <= window[1]]
            x = [100*float(r["x_over_c"]) for r in rows]
            cp = [float(r["su2"]) for r in rows]
            ax.plot(x, cp, ".-", color=color, label=CASES[name], lw=1.6, ms=7)
        ax.errorbar(x, [float(r["experiment"]) for r in rows], yerr=.02, fmt="o", ms=4.7,
                    capsize=2, color="#172b39", label="Tunnel ±0.02", zorder=5)
        ax.axvline(100*location, zorder=0, color="#9fabb3", ls="--", lw=1)
        ax.set_title(f"{eta:.0%} span   ·   Tap {45 if i == 0 else 36}", loc="left", fontsize=12)
        ax.set_xlabel("Chord (%)")
        if i == 0:
            ax.set_ylabel("Cp  ·  suction up")
            fig.legend(*ax.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.067,.89),
                       frameon=False, ncol=5, fontsize=10)
        ax.set_xlim(100*window[0], 100*window[1]+(.01 if i == 0 else .65))
        ax.invert_yaxis()
    ax = fig.add_subplot(grid[1, :])
    x = np.arange(len(reference)+1)
    for i, (name, color) in enumerate(zip(CASES, COLORS)):
        values = chord(name)
        delta = [(values[key]-ref)*1e4 for key, ref in reference.items()]
        bars = ax.bar(x+.20*(i-1.5), delta+[sum(delta)], color=color, width=.186)
        ax.annotate(f"{sum(delta):.2f}", (bars[-1].get_x()+.093, sum(delta)), xytext=(0, 4),
                    textcoords="offset points", ha="center", fontsize=8, rotation=90)
    ax.set_xticks(x, [f"{lo*100:.0f}–{hi*100:.0f}" for lo, hi in reference]+["Total"])
    ax.set_ylim(top=ax.get_ylim()[1]+3.5)
    ax.axhline(0, color="#6b7990", lw=.8)
    ax.set_title("Pressure drag relative to the repaired grid, by chord interval (%)", loc="left",
                 fontsize=13, pad=12)
    ax.set_ylabel("Drag counts")
    for axis in fig.axes:
        axis.spines[:].set_visible(False)
        axis.grid(axis="y", color="#dce5eb", lw=.8)
        axis.tick_params(colors="#364f65", length=0, pad=5)
        axis.set_axisbelow(True)
    with target.open("xb") as out:
        fig.savefig(out, dpi=130, format="png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    render(args.folder, args.target)
