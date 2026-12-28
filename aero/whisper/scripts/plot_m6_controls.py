"""Plot the matched flow controls from the compact M6 audit tables."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
import numpy as np


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def render(root, output):
    controls = read(root/"controls.csv")
    if [r["recipe"] for r in controls] != ["tunnel", "negative", "tmr"]:
        raise ValueError("Expected the three ordered flow controls")
    summary = read(root/"summary.csv")
    cases = [next(s["variant"] for s in summary if s["receipt_sha256"] == r["receipt_sha256"])
             for r in controls]
    sections = read(root/"sections.csv")
    references = read(root/"forces.csv")
    windows = read(root/"registration"/"windows.csv")
    taps = read(root/"taps.csv")
    ink, quiet = "#16344b", "#52677b"
    colors = ["#416dad", "#187969", "#b3501d"]
    labels = ["Baseline SA", "SA-neg", "SA-neg at TMR"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.2))
    fig.subplots_adjust(top=.81, bottom=.115, left=.15, right=.965, wspace=.35, hspace=.58)
    fig.text(.045, .93, "ONERA M6   /   Changing the model and flow conditions",
             color=ink, fontsize=19, weight="bold")
    fig.text(.045, .885, "One STEP mesh    •    3.06° incidence    •    Only the last run uses the TMR operating point",
             color=quiet, fontsize=11)
    for ax in axes.flat:
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color("#cad4dd")
        ax.tick_params(length=0, labelsize=9.5, colors=quiet, pad=6)
        ax.grid(axis="x", color="#e5ebf1", linewidth=.8)
        ax.set_axisbelow(True)
    ax = axes[0, 0]
    ax.set_title("Pressure drag on the TMR area", loc="left", weight="bold", color=ink, pad=14)
    values = [1e4*float(r["pressure_CD"]) for r in controls]
    external = [1e4*float(r["pressure_cd"]) for r in references]
    ax.axvspan(min(external), max(external), color="#b4c3cf", alpha=.65)
    ax.text(np.mean(external), 2.47, "TMR range", color=quiet, ha="center", fontsize=9)
    ax.set_xlim(min(external)-4, max(values)+6)
    for i, (value, color) in enumerate(zip(values, colors)):
        ax.plot(value, i, "o", ms=9, color=color)
        ax.text(value+.85, i, f"{value:.2f}", va="center", color=ink, fontsize=10)
    ax.set_xlabel("Drag counts  (1 count = 0.0001)", color=quiet)
    ax = axes[0, 1]
    ax.set_title("Upper surface peak |ΔCp|", loc="left", color=ink, weight="bold", pad=14)
    ax.axvline(.3, color="#ae3744", lw=1.3, ls="--")
    ax.text(.302, 2.47, "Limit 0.30", color="#ae3744", fontsize=9)
    for i, (case, color) in enumerate(zip(cases, colors)):
        for eta, dy, marker in [(.9, -.14, "o"), (.99, .14, "s")]:
            section, = (r for r in sections if r["variant"] == case and r["side"] == "upper"
                        and float(r["eta"]) == eta)
            peak = float(section["peak_abs_error"])
            ax.plot(peak, i+dy, marker=marker, ms=7, color=color)
            ax.text(peak+.012, i+dy, f"{eta:.0%}   {peak:.3f}", fontsize=9, va="center", color=ink)
    ax.set_xlim(.25, .665)
    for ax in axes[0]:
        ax.set_yticks(range(3), labels)
        ax.set_ylim(2.7, -.55)
    for ax, eta, title in zip(axes[1], [.44, .99], ["44% span   /   Recovery", "99% span   /   Shock"]):
        ax.set_title(title, loc="left", color=ink, weight="bold", pad=14)
        rows = [r for r in windows if r["variant"] == cases[-1] and float(r["eta"]) == eta]
        x = np.array([float(r["x"]) for r in rows])
        curves = np.array([[float(r[k]) for k in ("CFL3D", "FUN3D", "USM3D")] for r in rows])
        ax.fill_between(x, curves.min(axis=1), curves.max(axis=1), color="#a6b8c9", alpha=.8)
        ax.plot(x, curves.mean(axis=1), color=quiet, lw=1., ls="--", label="TMR codes")
        for case, label, color, style in zip(cases[::2], labels[::2], colors[::2], ["--", "-"]):
            values = [float(r["SU2"]) for r in windows if r["variant"] == case and float(r["eta"]) == eta]
            ax.plot(x, values, color=color, ls=style, lw=2, label=label)
        ports = [r for r in taps if r["variant"] == cases[0] and r["side"] == "upper"
                 and float(r["eta"]) == eta and min(x) <= float(r["x_over_c"]) <= max(x)]
        ax.scatter([float(r["x_over_c"]) for r in ports], [float(r["experiment"]) for r in ports],
                   color=ink, marker="o", s=25, zorder=8, label="Test 2308")
        ax.set(xlim=(min(x), max(x)))
        ax.set_xlabel("x/c", color=quiet)
        ax.set_ylabel("Upper Cp", color=quiet)
        ax.invert_yaxis()
    axes[1, 0].legend(loc="upper center", bbox_to_anchor=(1.16, -.24), ncol=4, frameon=False, fontsize=10)
    with output.open("xb") as handle:
        fig.savefig(handle, dpi=155, format="png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    render(args.folder, args.output)
