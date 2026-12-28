"""Compare solved y+ on the retained flat-plate grids, preserving peak samples."""
import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(folder, output):
    ink, grey, red, green = "#173753", "#526986", "#ae411b", "#007563"
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.subplots_adjust(top=.74, left=.095, right=.95, bottom=.22)
    fig.text(.07, .898, "Flat plate    /    Solved wall y+", color=ink, size=18, weight="bold")
    fig.text(.07, .817, "137 × 97 grid    •    7,500 iterations each    •    113 samples per wall", size=11, color=ink)
    ax.set(xscale="log", xlim=(.00028, 2.5), ylim=(0, 2.37))
    ax.set_xticks([.0004, .001, .01, .1, 1., 2.], ["0.0004", "0.001", "0.01", "0.1", "1", "2"])
    ax.set_xlabel("Distance along plate (m)   ·   log scale", color=ink, labelpad=7)
    ax.set_ylabel("y+", color=ink, rotation=0, labelpad=14)
    ax.spines[:].set_visible(False)
    ax.tick_params(which="both", length=0, colors=ink)
    ax.grid(axis="y", color="#dde4ea")
    ax.axhline(1, lw=1.2, ls="--", color=ink)
    for folder_name, color, label, y in [("target-1", red, "Initial · 5.180 µm", 2.06),
                                         ("target-0.5", grey, "Half · 2.590 µm", 1.42),
                                         ("corrected", green, "Corrected · 2.153 µm", .41)]:
        with (folder/folder_name/"wall.csv").open() as stream:
            rows = [(float(r["x_m"]), float(r["y_plus"])) for r in csv.DictReader(stream)]
        if rows[0] != (0., 0.) or len(rows) != 113 or rows[1][1] != max(v for _, v in rows):
            raise ValueError("Expected the recorded plate origin, peak and full wall")
        x, yp = zip(*rows[1:])
        ax.plot(x, yp, color=color, label=label, lw=2, marker=".", markersize=3)
        ax.scatter(*rows[1], color=color, s=36, zorder=3)
        ax.annotate(f"{yp[0]:.3f}", rows[1], xytext=(.00064, y), color=color,
                    va="center", weight="bold", arrowprops=dict(arrowstyle="-", color=color))
    ax.legend(frameon=False, loc="upper right", fontsize=10)
    fig.text(.07, .037, "Dashed line marks y+ = 1. The zero sample at x = 0 is omitted from the log axis.",
             color=grey, size=9)
    fig.savefig(output, dpi=145)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    plot(args.folder, args.output)
