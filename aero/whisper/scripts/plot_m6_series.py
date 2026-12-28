"""Plot the archived M6 systematic refinement and domain comparisons."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


def read(root, name):
    with (root/(name+".csv")).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def render(root, output):
    colors = ["#8594ad", "#4075af", "#008472"]
    ink, muted, alert = "#122e49", "#435b71", "#a4363f"
    names = ["cad-series-"+n+"-matched" for n in ("c", "m", "f", "f2", "f4")]
    labels = ["Coarse", "Medium", "Fine"]
    rows = {r["variant"]: r for r in read(root, "summary")}
    taps = read(root, "taps")
    samples = read(root, "registration/windows")
    decision = json.loads((root/"decision/decision.json").read_text(encoding="utf-8"))
    if decision["candidate"]["receipt_sha256"] != rows[names[2]]["receipt_sha256"]:
        raise ValueError("Candidate differs from the numerical decision")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.3))
    fig.subplots_adjust(left=.085, right=.965, top=.765, bottom=.125, wspace=.28, hspace=.53)
    fig.text(.045, .933, "ONERA M6   /   Pressure recovery and grid sensitivity",
             fontsize=20, color=ink, weight="bold")
    fig.text(.045, .885, "Test 2308     •     318k, 898k and 2.55M cells     •     One sharp STEP wing",
             color=muted, fontsize=12)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        for edge in ("bottom", "left"):
            ax.spines[edge].set_color("#c4ced8")
        ax.tick_params(length=0, labelsize=10, colors=muted, pad=6)
        ax.grid(color="#e1e8ec", alpha=.8, linewidth=.8)
        ax.set_axisbelow(True)
    for ax, eta, title in zip(axes[0], (.44, .99), ("44% span · Midspan recovery", "99% span · Outboard shock")):
        ax.set_title(title, loc="left", color=ink, weight="bold", pad=12)
        for name, label, color in zip(names[:3], labels, colors, strict=True):
            w = [r for r in samples if r["variant"] == name and float(r["eta"]) == eta]
            x = [float(r["x"]) for r in w]
            ax.plot(x, [float(r["SU2"]) for r in w], color=color, lw=2, label=label)
        ref = np.array([[float(r[k]) for k in ("CFL3D", "USM3D", "FUN3D")] for r in w])
        ax.fill_between(x, ref.min(axis=1), ref.max(axis=1), color="#e3a86e", alpha=.3)
        ax.plot(x, ref.mean(axis=1), ls="--", color="#ac5c1d", label="TMR codes")
        pts = [r for r in taps if r["variant"] == names[2] and r["side"] == "upper"
               and float(r["eta"]) == eta and x[0] <= float(r["x_over_c"]) <= x[-1]]
        ax.scatter([float(r["x_over_c"]) for r in pts], [float(r["experiment"]) for r in pts],
                   s=26, color=ink, zorder=5, label="Experiment")
        ax.set_xlim(x[0], x[-1])
        ax.set_ylabel("Upper Cp", color=muted)
        ax.set_xlabel("x/c", color=muted)
        ax.invert_yaxis()
    axes[0, 0].legend(loc="upper center", bbox_to_anchor=(1.14, 1.41), ncol=5,
                      frameon=False, fontsize=10, columnspacing=1.5)
    ax = axes[1, 0]
    ax.set_title("90% span · Leading-edge ports", loc="left", color=ink, weight="bold", pad=12)
    for name, color in zip(names[:3], colors):
        w = [r for r in samples if r["variant"] == name and float(r["eta"]) == .90]
        ax.plot([float(r["x"]) for r in w], [float(r["SU2"]) for r in w], color=color, lw=2)
    for row in read(root, "registration/station5"):
        if row["tap"] not in ("1", "45", "44"):
            continue
        x, y = float(row["x"]), float(row["cp2308"])
        ax.errorbar(x, y, .02, marker="o", color=ink, capsize=3, zorder=5)
        ax.annotate("Tap "+row["tap"], (x, y), xytext=(9, -3), textcoords="offset points", color=ink)
    ax.set_xlabel("x/c", color=muted)
    ax.set_ylabel("Upper Cp", color=muted)
    ax.invert_yaxis()
    ax = axes[1, 1]
    ax.set_title("Fine mesh · Farfield sensitivity", loc="left", color=ink, weight="bold", pad=12)
    keys = ["CL", "CD", "CMy", "pressure_CD"]
    y = np.arange(len(keys))
    limit = 100*decision["limits"]["maximum_domain_change"]
    ax.axvline(limit, color=alert, lw=1.5, ls="--", label=f"Limit {limit:g}%")
    for name, label, color, offset in zip(names[3:], ["2× extent", "4× extent"], ["#4075af", "#008472"], [-.17, .17]):
        vals = [100*abs(float(rows[name][k])/float(rows[names[2]][k])-1) for k in keys]
        ax.barh(y+offset, vals, color=color, height=.28, label=label)
    ax.set_yticks(y, ["Lift", "Drag", "Pitch", "Pressure drag"])
    ax.set_xlabel("Absolute change from base (%)", color=muted)
    ax.invert_yaxis()
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.26), ncol=3, frameon=False, fontsize=10)
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.folder, args.output)
