"""Plot the matched four-grid study and the original near-nose pressure pairs."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def render(root, output):
    def read(name):
        with (root/name).open(encoding="utf-8", newline="") as stream:
            return list(csv.DictReader(stream))

    decision = json.loads((root/"decision/decision.json").read_text(encoding="utf-8"))
    rows = read("pitch.csv")
    if ([r["variant"] for r in rows] != ["cad-series-"+x for x in "cmfx"] or
            [r["receipt_sha256"] for r in rows[1:]] !=
            [r["receipt_sha256"] for r in decision["gates"]["grid"]["runs"]]):
        raise ValueError("Grid sequence does not match decision")

    def values(key):
        return np.array([float(row[key]) for row in rows])

    navy, teal, rust, blue = "#173248", "#00766a", "#ae4226", "#4369ad"
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4))
    fig.subplots_adjust(left=.09, bottom=.13, top=.79, right=.96, hspace=.57, wspace=.26)
    fig.text(.065, .925, "ONERA M6    /    Four grids and the 90% pressure pair",
             fontsize=20, color=navy, weight="bold")
    fig.text(.065, .875, "SU2 8.5.0    •    Test 2308    •    Fixed outer boundary    •    Sharp trailing edge",
             fontsize=12, color=navy)
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#afbdc6")
        ax.grid(axis="y", color="#dee7ec")
        ax.tick_params(colors=navy, length=0, pad=6)
        ax.set_axisbelow(True)
    a, b, c, d = axes.flat
    for ax, title in zip(axes.flat, ["Drag contributions · counts", "Pitch change · 10⁻³",
                                    "Pressure center · mm from root apex", "Upper ports · absolute Cp separation"]):
        ax.set_title(title, loc="left", color=navy, weight="bold", pad=12)
    grids = ["0.32M", "0.90M", "2.55M", "7.10M"]
    for ax in (a, c):
        ax.set_xticks(range(4), grids)
        ax.set_xlabel("Volume cells", color=navy)
        ax.margins(x=.09, y=.18)
    for key, label, color in [("pressure_cd", "Pressure", teal), ("friction_cd", "Shear", blue)]:
        y = 1e4*values(key)
        a.plot(y, "o-", color=color, lw=2, label=label)
        a.annotate(f"{y[-1]:.1f}", (3, y[-1]), xytext=(0, 9), textcoords="offset points",
                   ha="center", color=color)
    a.legend(frameon=False, ncol=2, loc="upper right")
    x = np.arange(3)
    for key, offset, color, label in [("delta_force_cmy", -.18, rust, "Force"),
                                      ("delta_arm_cmy", .18, blue, "Lever")]:
        b.bar(x+offset, [1000*float(r[key]) for r in rows[1:]], width=.34, color=color, label=label)
    b.axhline(0, color=navy, lw=.8)
    b.scatter(x, 1000*np.diff(values("pressure_cmy")), color=navy, marker="D", label="Net pressure", zorder=3)
    b.set_xticks(x, ["0.32 → 0.90M", "0.90 → 2.55M", "2.55 → 7.10M"])
    b.legend(frameon=False, loc="lower center", bbox_to_anchor=(.5,-.33), ncol=3)
    center = 1000*values("effective_x_m")
    c.plot(center, "o-", color=teal, lw=2)
    for i, value in enumerate(center):
        c.annotate(f"{value:.1f}", (i, value), xytext=(0, 10), textcoords="offset points", ha="center", color=navy)
    sweep = [r for r in read("station5-sweep.csv") if r["nominal_mach"] == "0.84"]
    for station, color, label in [(6, blue, "Station 6"), (5, rust, "Station 5")]:
        splits = [abs(float(r[f"s{station}_cp45"])-float(r[f"s{station}_cp44"])) for r in sweep]
        d.plot(splits, "o-", lw=2, label=label, color=color)
    d.set_xticks(range(8), ["0", "0 repeat", "1", "2", "3", "4", "5", "6"])
    d.set_xlabel("Nominal incidence (degrees) at Mach 0.84", color=navy)
    d.legend(frameon=False, ncol=2, loc="center")
    fig.text(.065, .026, "AGARD AR-138, Tables B1-10 through B1-17    •    Both readings retained at their published positions",
             fontsize=10, color=navy)
    fig.savefig(output, dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.root, args.output)
