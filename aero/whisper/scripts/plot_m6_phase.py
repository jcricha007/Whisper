"""Compare M6 chordwise drag, outboard pressure and mass from the audited CSVs."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


CASES = {"cad-edges": "Swept edges", "cad-aft": "60–80% chord",
         "cad-trailing": "Trailing edge", "cad-wake": "Wake"}
COLORS = ["#546881", "#00796d", "#bb581a", "#5951b0"]


def render(folder, target):
    def data(filename):
        with (folder/(filename+".csv")).open(encoding="utf8", newline="") as stream:
            return list(csv.DictReader(stream))

    regions = data("regions")
    sections = data("sections")
    mass = {row["variant"]: row for row in data("flux-summary")}
    fig, axes = plt.subplots(3, 1, height_ratios=[1.4, 1, .95], figsize=(11, 9.8))
    fig.subplots_adjust(left=.092, right=.965, top=.84, bottom=.06, hspace=.62)
    fig.text(.09, .946, "ONERA M6    /    Where the CAD grids differ", weight="bold",
             fontsize=20, color="#172e45")
    fig.text(.09, .912, "Mach 0.8395    •    3.06° incidence    •    One refinement at a time",
             fontsize=11, color="#405770")
    for ax in axes:
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color="#dce4eb", lw=.8)
        ax.tick_params(length=0, pad=6, colors="#364f65")
        ax.set_axisbelow(True)

    def chord(case):
        return {(float(r["start"]), float(r["stop"] or 1)): float(r["pressure_cd"])
                for r in regions if r["partition"] == "chord" and r["variant"] == case}

    reference = chord("clean-extended")
    x = np.arange(len(reference)+1)
    a, b, c = axes
    for i, (case, label) in enumerate(CASES.items()):
        name = case+"-matched"
        pieces = chord(name)
        delta = [(pieces[key]-v)*1e4 for key, v in reference.items()]
        a.bar(x+.19*(i-1.5), delta+[sum(delta)], .17, color=COLORS[i], label=label)
        peaks = [float(r["peak_abs_error"]) for r in sections
                 if r["variant"] == name and r["side"] == "upper"]
        b.bar(np.arange(7)+.19*(i-1.5), peaks, .17, color=COLORS[i])
    a.set_xticks(x, [f"{lo*100:.0f}–{hi*100:.0f}" for lo, hi in reference]+["Total"])
    a.axhline(0, lw=.75, color="#607889")
    a.set_title("Pressure drag relative to the repaired wing, by chord interval (%)", loc="left", pad=10)
    a.set_ylabel("Drag counts")
    fig.legend(*a.get_legend_handles_labels(), frameon=False, loc="upper left",
               bbox_to_anchor=(.08,.903), ncol=4, fontsize=10)
    b.set_title("Peak upper-surface pressure error, by span station", loc="left", pad=9)
    b.set_xticks(np.arange(7), [f"{float(r['eta']):.0%}" for r in sections
                              if r["variant"] == "clean-extended" and r["side"] == "upper"])
    b.axhline(.30, color="#9c342e", lw=1.5, ls="--")
    b.text(0,.315,"Limit 0.30", color="#9c342e")
    b.set_ylabel("Absolute ΔCp")
    labels = ["Repaired"]+list(CASES.values())
    c.set_title("Maximum numerical mass imbalance over 20 restart steps", loc="left", pad=10)
    c.set_yscale("log")
    values = [float(mass[key]["max_imbalance"]) for key in ["clean", *CASES]]
    c.scatter(range(5), values, color=["#273c54", *COLORS], s=65)
    c.set_ylim(min(values)*.33, .004)
    c.set_xticks(range(5), labels)
    c.set_xlim(-.55, 4.55)
    c.axhline(.001, color="#9c342e", lw=1.5, ls="--")
    c.text(-.48,.0014,"Limit 0.001", color="#9c342e")
    c.set_ylabel("Fraction of inflow")
    for i, value in enumerate(values):
        c.text(i, value*2.2, f"{value:.2e}", ha="center", fontsize=9)
    with target.open("xb") as out:
        fig.savefig(out, format="png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    render(args.folder, args.target)
