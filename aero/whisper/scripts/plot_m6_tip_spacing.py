"""Contrast two independent grid changes and two public pressure records."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def plot(folder, image):
    runs = [r["variant"] for r in read(folder/"summary.csv")]
    if runs != [f"cad-series-tip-{tag}-matched" for tag in ("core", "core2", "normal")]:
        raise ValueError("Expected the shared control followed by the two independent trials")
    taps = read(folder/"taps.csv")
    records = read(folder/"records"/"port-intervals.csv")
    curves = read(folder/"registration"/"windows.csv")
    ink, orange, green, blue, grey = "#172e46", "#a44116", "#006b60", "#3655a5", "#596f82"
    colors = (grey, green, blue)
    labels = ("Control", "Finer volume", "Thinner first layer")
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.4), facecolor="white",
                             gridspec_kw=dict(height_ratios=[1.42, 1]))
    fig.subplots_adjust(left=.09, right=.96, top=.77, bottom=.15, hspace=.62, wspace=.27)
    fig.text(.066, .929, "ONERA M6    /    Two changes at the wing tip", size=20, color=ink, weight="bold")
    fig.text(.066, .879, "Upper surface    •    Test 2308    •    Each change starts from the same 3.49 million cell grid",
             size=12, color=ink)
    (nose, tip), (record, delta) = axes
    for panel, title in zip(axes.flat, ["90% span   /   Leading edge", "99% span   /   Pressure recovery",
                                        "Share of nose pressure drop by tap 45", "99% span   /   Change from control"]):
        panel.spines[:].set_visible(False)
        panel.tick_params(length=0, labelsize=10, colors=ink)
        panel.grid(axis="y", color="#dce4ea")
        panel.set_axisbelow(True)
        panel.set_title(title, color=ink, loc="left", fontsize=12, weight="bold", pad=13)
    def selected(run, eta, pins):
        rows = {r["tap"]: r for r in taps if r["variant"] == run and r["side"] == "upper"
                and float(r["eta"]) == eta}
        return [rows[str(tap)] for tap in pins]
    grid = []
    for i, run in enumerate(runs):
        series = selected(run, .90, [1, 45, 44, 43])
        nose.plot([100*float(r["x_over_c"]) for r in series], [float(r["su2"]) for r in series],
                  lw=(5, 3, 1.6)[i], ls=("-", "--", ":")[i], color=colors[i])
        window = [r for r in curves if r["variant"] == run and float(r["eta"]) == .99]
        x = np.array([100*float(r["x"]) for r in window])
        cp = np.array([float(r["SU2"]) for r in window])
        if len(x) != 121 or (i and not np.allclose(x, grid[0], atol=1e-10, rtol=0)):
            raise ValueError("Pressure samples moved")
        if not i:
            grid = (x, cp)
        else:
            delta.plot(x, cp-grid[1], color=colors[i], lw=2, ls=("-", "--")[i-1])
        tip.plot(x, cp, color=colors[i], lw=(5, 3, 1.6)[i], ls=("-", "--", ":")[i], label=labels[i])
    for panel, eta, pins in [(nose, .9, [1, 45, 44, 43]), (tip, .99, [37, 36, 35])]:
        for i, row in enumerate(selected(runs[0], eta, pins)):
            xy = 100*float(row["x_over_c"]), float(row["experiment"])
            panel.scatter(*xy, color=orange, s=46, zorder=4, label=None if i else "Tunnel")
            offset = (5, 14) if row["tap"] == "44" else (6, 6)
            panel.annotate("#"+row["tap"], xy, xytext=offset, textcoords="offset points",
                           size=10, color=orange)
        panel.set_ylabel("Cp", rotation=0, labelpad=11, color=ink)
        panel.set_xlabel("Local chord (%)", color=ink, labelpad=6)
    nose.set(xlim=(-.02, 1.48), ylim=(.86, -.82))
    tip.set_ylim(-.1, -1.1)
    for panel in (tip, delta):
        panel.set_xlim(12, 26)
        panel.axvline(17.991, color=orange, lw=1, ls=":")
    delta.set_xlabel("Local chord (%)", color=ink, labelpad=6)
    delta.set_ylabel("ΔCp", rotation=0, labelpad=12, color=ink)
    tip.legend(loc="lower left", frameon=False, fontsize=9)
    stations = np.arange(3)
    for i, test in enumerate(("2308", "2565")):
        data = {r["station"]: float(r["fraction_1_to_44"])*100 for r in records
                if r["test"] == test and r["first"] == "1" and r["second"] == "45"}
        values = [data[k] for k in ("5", "6", "7")]
        bars = record.bar(stations+(i-.5)*.36, values, .33, color=(orange, "#d7955b")[i], label=test)
        record.bar_label(bars, fmt="%.1f", padding=3, color=ink, fontsize=9)
    record.set(xticks=stations, xticklabels=["90% span", "96% span", "99% span"], ylim=(0, 125),
               yticks=[0, 50, 100], yticklabels=["0%", "50%", "100%"])
    record.legend(loc="upper right", ncol=2, frameon=False, fontsize=9)
    fig.text(.067, .046, "Nose share = (Cp₁ − Cp₄₅) / (Cp₁ − Cp₄₄)    •    Dotted vertical line marks tap 36. "
             "All port locations are unchanged.", size=10, color=grey)
    fig.savefig(image, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("image", type=Path)
    args = parser.parse_args()
    plot(args.folder, args.image)
