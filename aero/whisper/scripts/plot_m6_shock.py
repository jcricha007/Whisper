"""Display normalized wing sections and pressure windows from the M6 audit."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


BLEND = "cad-outer-recovery-trailing-wake-matched"
MID = "cad-outer-recovery-trailing-wake-mid-matched"
CAP = "cad-outer-cap-matched"
SHOCK = "cad-outer-cap-shock-ports-matched"
TIGHT = "cad-outer-cap-shock-ports-tight-matched"
EDGE = "cad-closure-matched"
INK, GREEN, ORANGE, BLUE = "#193752", "#008475", "#c45327", "#5e70ae"


def render(folder, target):
    def read(name):
        with (folder/(name+".csv")).open(encoding="utf-8", newline="") as file:
            return list(csv.DictReader(file))

    def select(data, variant, eta, *fields):
        return np.array([[float(r[k]) for k in fields] for r in data
                         if r["variant"] == variant and float(r["eta"]) == eta]).T

    geometry = read("registration/geometry")
    windows = read("registration/windows")
    taps = [r for r in read("taps") if r["side"] == "upper"]
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.2))
    fig.subplots_adjust(left=.08, right=.97, top=.82, bottom=.09, wspace=.22, hspace=.47)
    fig.text(.08, .933, "ONERA M6    /    Recovery and trailing-edge sensitivity",
             color=INK, size=21, weight="bold")
    fig.text(.08, .885, "Test 2308    •    Upper-surface pressure    •    Shading spans CFL3D, FUN3D and USM3D",
             color=INK, size=11)
    for ax in axes.flat:
        ax.spines[["right", "top"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#bed0d9")
        ax.tick_params(colors=INK, labelsize=9)
        ax.grid(color="#e1eaef", linewidth=.7)
        ax.set_axisbelow(True)
        ax.set_xlabel("Chord position (%)", color=INK)
    for ax, eta, base, trial, labels, title in (
        (axes[0, 0], .44, BLEND, MID, ("Combined", "Midspan"), "44% span   /   Midspan recovery"),
        (axes[1, 0], .90, CAP, SHOCK, ("Rounded tip", "Refined"), "90% span   /   Leading edge"),
        (axes[1, 1], .99, CAP, SHOCK, ("Rounded tip", "Refined"), "99% span   /   Shock region"),
    ):
        x, cp, *codes = select(windows, base, eta, "x", "SU2", "CFL3D", "FUN3D", "USM3D")
        u, trial_cp = select(windows, trial, eta, "x", "SU2")
        xx, obs = select(taps, base, eta, "x_over_c", "experiment")
        shown = (x.min() <= xx) & (xx <= x.max())
        ax.fill_between(100*x, np.min(codes, axis=0), np.max(codes, axis=0),
                        color="#b5c6d9", edgecolor="#8ca1b8", linewidth=1.6)
        ax.plot(100*x, cp, "--", color=ORANGE, lw=2.1, label=labels[0])
        ax.plot(100*u, trial_cp, color=GREEN, lw=2.2, label=labels[1])
        if eta == .99:
            w, fine = select(windows, TIGHT, eta, "x", "SU2")
            ax.plot(100*w, fine, color=BLUE, lw=2., label="Narrow band")
        ax.scatter(100*xx[shown], obs[shown], color=INK, edgecolor="white", s=53, zorder=5, label="Tunnel")
        ax.set_title(title, loc="left", weight="bold", color=INK, pad=11)
        ax.invert_yaxis()
        ax.set_ylabel("Pressure coefficient", color=INK)
        ax.legend(fontsize=9, loc="best", framealpha=.93, edgecolor="none")
    ax = axes[0, 1]
    x, t, original, sharp = select(geometry, BLEND, .44, "x", "thickness_over_c",
                                    "nasa_root_over_c", "nasa_sharp_over_c")
    ax.set_title("44% span   /   Aft thickness vs NASA root", loc="left", weight="bold", color=INK, pad=11)
    ax.set_ylabel("Full thickness (% chord)", color=INK)
    ax.plot(100*x, 100*original, ":", lw=2.2, color=INK, label="Original root")
    ax.plot(100*x, 100*sharp, "-.", lw=1.7, color=BLUE, label="Sharp root")
    ax.plot(100*x, 100*t, "--", color=ORANGE, lw=2, label="Combined")
    u, wedge = select(geometry, EDGE, .44, "x", "thickness_over_c")
    ax.plot(100*u, 100*wedge, color=GREEN, lw=2, label="Wedge trial")
    ax.set_xlim(95, 100.15)
    ax.set_ylim(-.03, 1.49)
    ax.legend(fontsize=9, loc="upper right", edgecolor="none")
    with target.open("xb") as out:
        fig.savefig(out, format="png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("target", type=Path)
    args = parser.parse_args()
    render(args.folder, args.target)
