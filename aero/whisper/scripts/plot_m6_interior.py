"""Render the fixed-surface comparison from the archived audit tables."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


CASES = ("cad-outer-cap-shock-ports", "cad-normal", "cad-volume", "cad-coupled", "cad-nested")
LABELS = ("Control", "Wall-normal", "Volume", "Both", "Finer core")
INK = "#16344b"
COLORS = ["#71859a", "#5173af", "#178472", "#633c95", "#c0552c"]


def render(folder, target):
    def read(name):
        with (folder/"registration"/(name+".csv")).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def single(data, **where):
        item, = (r for r in data if all(r[key] == str(v) for key, v in where.items()))
        return item

    ports = read("apertures")
    windows = read("local-drag")
    effects = read("effects")
    fig, axes = plt.subplots(2, 2, figsize=(13.3, 8.4))
    fig.subplots_adjust(left=.103, right=.965, top=.82, bottom=.105, wspace=.36, hspace=.54)
    fig.text(.05, .93, "ONERA M6    /    What changed beneath the same wing surface?",
             fontsize=20, color=INK, weight="bold")
    fig.text(.05, .88, "Test 2308    •    31,284 surface nodes    •    1,200 iterations before the drag check",
             fontsize=11, color=INK)
    for ax in axes.flat:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#bdcdd8")
        ax.tick_params(colors=INK, labelsize=9, length=0, pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#e3eaef", linewidth=.8)
    a, b, c, d = axes.flat
    a.set_title("90% span   /   Original port readings", loc="left", pad=12, color=INK, weight="bold")
    for i, tap in enumerate((45, 44)):
        r = single(ports, variant=CASES[0], eta=.9, tap=tap)
        a.plot([float(r["minimum"]), float(r["maximum"])], [i, i], color="#b2c6dd", lw=9,
               label="Control aperture range" if i == 0 else None)
        a.scatter(float(r["mean"]), i, color=INK, zorder=3, s=48,
                  label="Disk mean" if i == 0 else None)
        a.errorbar(float(r["measured"]), i+.16, xerr=.02, fmt="o", ms=6, capsize=4,
                   color=COLORS[-1], label="Tunnel ±0.02" if i == 0 else None)
    a.set_yticks([0, 1], ["Tap 45", "Tap 44"])
    a.set_ylim(1.6, -.38)
    a.set_xlabel("Pressure coefficient", color=INK)
    a.legend(frameon=False, loc="lower right", fontsize=8)
    b.set_title("99% span   /   Tap 36 absolute error", loc="left", pad=12, color=INK, weight="bold")
    gaps = [abs(float(single(ports, variant=k, eta=.99, tap=36)["measured"]) -
                float(single(ports, variant=k, eta=.99, tap=36)["nominal"])) for k in CASES]
    b.axvline(.30, ls="--", c=INK, lw=1.2)
    for i, gap in enumerate(gaps):
        b.scatter(gap, i, s=78, color=COLORS[i])
        b.annotate(f"{gap:.4f}", (gap, i), xytext=(10, -3), textcoords="offset points", color=INK)
    b.set_xlim(min(.296, min(gaps)-.003), max(gaps)+.009)
    b.set_yticks(range(5), LABELS)
    b.set_ylim(4.55, -.55)
    b.set_xlabel("Absolute Cp error    /    dashed line at 0.300", color=INK)
    c.set_title("Drag change from the outboard control", loc="left", pad=12, color=INK, weight="bold")
    y = np.arange(4)
    for key, label, shift, col in [("pressure_counts", "Pressure", -.16, COLORS[2]),
                                   ("friction_counts", "Friction", .16, COLORS[1])]:
        delta = [float(single(effects, effect=name)[key]) for name in ("normal", "volume", "coupled")]
        delta.append(delta[-1]+float(single(effects, effect="nested_minus_coupled")[key]))
        c.barh(y+shift, delta, height=.30, label=label, color=col)
    c.axvline(0, color=INK, lw=.9)
    c.set_yticks(y, LABELS[1:])
    c.invert_yaxis()
    c.set_xlabel("Drag counts    /    negative means lower drag", color=INK)
    c.legend(frameon=False, ncols=2, loc="upper center", bbox_to_anchor=(.5, -.20), fontsize=9)
    d.set_title("Pressure gap from the repaired mesh", loc="left", pad=12, color=INK, weight="bold")
    zones = ["nose", "shock", "recovery", "trailing", "remaining"]
    for variant, label, off, col in [(CASES[0], "Control", -.16, COLORS[0]), (CASES[-1], "Finer core", .16, COLORS[-1])]:
        values = [float(single(windows, variant=variant, window=z)["pressure_counts"]) -
                  float(single(windows, variant="clean", window=z)["pressure_counts"]) for z in zones]
        d.barh(np.arange(5)+off, values, height=.29, color=col, label=label)
    d.set_yticks(range(5), ["90% nose", "99% shock", "Recovery", "Trailing edge", "Remainder"])
    d.axvline(0, color=INK, lw=.9)
    d.invert_yaxis()
    d.set_xlabel("Pressure drag counts    /    1 count = 0.0001", color=INK)
    d.legend(loc="upper right", fontsize=9, frameon=False)
    with target.open("xb") as f:
        fig.savefig(f, format="png", dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("target", type=Path)
    options = parser.parse_args()
    render(options.folder, options.target)
