"""Compare both local mesh experiments with F on identical M6 pressure taps."""
import argparse
import csv
from pathlib import Path

import numpy as np


def compare(path, *, interior=False):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    names = ("fixed", "interior", "inboard") if interior else ("f", "fixed", "inboard")
    sets = [[r for r in rows if r["variant"] == f"cad-series-{name}-matched"] for name in names]
    def support(group):
        return [(r["eta"], r["side"], r["tap"], r["x_over_c"], r["experiment"]) for r in group]
    baseline = support(sets[0])
    if len(set(baseline)) != 272 or any(support(g) != baseline for g in sets[1:]):
        raise ValueError("Both comparisons must retain all control samples in order")
    eta = np.array([float(r["eta"]) for r in sets[0]])
    chord = np.array([float(r["x_over_c"]) for r in sets[0]])
    upper = np.array([r["side"] == "upper" for r in sets[0]])
    values = np.array([[float(r["su2"]) for r in group] for group in sets] +
                      [[float(r["experiment"]) for r in sets[0]]])
    if not np.isfinite(values).all():
        raise ValueError("Nonfinite Cp comparison")
    changes = []
    for station in np.unique(eta):
        ids = np.flatnonzero(eta == station)
        row = dict(eta=station, samples=len(ids))
        for label, data in zip((names[1], "remesh"), values[1:3], strict=True):
            delta = np.abs(data[ids]-values[0, ids])
            peak = ids[delta.argmax()]
            row.update({label+"_max": delta.max(), label+"_x": chord[peak],
                        label+"_side": sets[0][peak]["side"], label+"_over_002": int(sum(delta > .02))})
        changes.append(row)
    section = upper & (eta == .2) & (chord >= .4) & (chord <= .79)
    order = np.argsort(chord[section])
    return changes, chord[section][order], values[:, section][:, order]


def render(folder, *, interior=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    changes, x, cp = compare(folder/"taps.csv", interior=interior)
    reference, trial, key = ("Fixed surface", "Finer volume", "interior") if interior else (
        "Original F", "Outer mesh fixed", "fixed")
    with (folder/"tap-shifts.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(changes[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(changes)
    ink, teal, orange, slate = "#152e44", "#006f65", "#bd512d", "#577b9e"
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 5.8))
    fig.subplots_adjust(left=.077, right=.96, top=.70, bottom=.23, wspace=.29)
    title = "Inboard volume refinement" if interior else "Refining the inboard wing"
    fig.text(.055, .89, "ONERA M6    /    "+title, fontsize=20, weight="bold", color=ink)
    fig.text(.055, .82, "Test 2308    •    SU2 8.5.0    •    272 pressure samples per run    •    Same flow settings and domain",
             fontsize=11, color=ink)
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#b0bdca")
        ax.tick_params(colors=ink, length=0, pad=6)
        ax.grid(axis="y", color="#e2e8ee", linewidth=.7)
        ax.set_axisbelow(True)
    left.set_title("Upper pressure at 20% span", loc="left", pad=12, color=ink, weight="bold")
    left.axvspan(.55, .68, color="#e7f5f2")
    for series, label, color, style in zip(cp[:3], (reference, trial, "Full remesh"),
                                            (slate, teal, orange), ("--", "-", ":"), strict=True):
        left.plot(x, series, style, color=color, linewidth=2.2, marker="o",
                  markersize=8 if color == slate else 4, markerfacecolor="white" if color == slate else color,
                  markeredgewidth=1.6, label=label)
    left.scatter(x, cp[3], color=ink, marker="x", s=48, label="Tunnel", zorder=5)
    left.set_ylabel("Pressure coefficient, Cp")
    left.invert_yaxis()
    left.xaxis.set_major_formatter(PercentFormatter(1, 0))
    left.set_xlabel("Chord position")
    left.legend(loc="lower left", frameon=False, fontsize=9)
    right.set_title("Largest pressure change from control" if interior else "Largest pressure change from F",
                    loc="left", pad=12, color=ink, weight="bold")
    ticks = np.arange(len(changes))
    right.set_yscale("log")
    right.vlines(ticks, [r[key+"_max"] for r in changes], [r["remesh_max"] for r in changes],
                 color="#b2c3cc", lw=2)
    for name, color, label in ((key, teal, trial), ("remesh", orange, "Full remesh")):
        right.scatter(ticks, [r[name+"_max"] for r in changes], s=65, color=color, label=label, zorder=3)
    right.set_xticks(ticks, [f"{r['eta']:.0%}" for r in changes])
    right.set_xlabel("Span station")
    right.set_ylabel("Maximum absolute Cp change (log scale)")
    right.set_ylim(6e-6, .75)
    right.set_yticks([1e-5, 1e-4, 1e-3, 1e-2, .1], [".00001", ".0001", ".001", ".01", ".1"])
    right.minorticks_off()
    right.legend(ncol=2, frameon=False, fontsize=9, loc="upper left")
    note = ("The control and finer volume share the same surface and wall layers. Each tick at right represents a tenfold change."
            if interior else "The right panel compares both surfaces against F. Each tick represents a tenfold change.")
    fig.text(.055, .065, "Shading marks the targeted chord range. "+note, fontsize=10, color=ink)
    fig.savefig(folder/"comparison.png", dpi=135)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--interior", action="store_true", help="Compare with the fixed surface control")
    args = parser.parse_args()
    render(args.folder, interior=args.interior)
