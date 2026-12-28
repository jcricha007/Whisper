"""Regenerate small, portable load and pressure comparisons from the sealed runs."""
import argparse
import csv
from pathlib import Path

from whisper.qualification.capture import fresh
from whisper.qualification.m6_continue import BASE, TARGET, CONTROL, VARIANT, FINER, assess
from whisper.su2_results import parse_su2_history


def save(folder, name, rows):
    with (folder/name).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def compare(runs, folder):
    windows, sections, summaries, samples, traces = [], [], [], [], {}
    for name in (CONTROL, VARIANT, FINER):
        stem = name.removeprefix("cad-")
        parent, root = runs/(stem+"-run"), runs/(stem+"-1800")
        result = assess(parent, root)
        if result["variant"] != name or len(result["sections"]) != 14:
            raise ValueError("Unexpected mesh or station set")
        for row in result["windows"]:
            windows.append(dict(variant=name, **row))
        first, last = result["original_loads"], result["surface_loads"]
        bound = result["inputs"]
        summaries.append(dict(variant=name, parent=result["parent_receipt_sha256"],
                              receipt=result["receipt_sha256"], restart_sha256=bound["solution_flow.dat"],
                              solver_sha256=result["solver_sha256"], config_sha256=result["config_sha256"],
                              added_rows=result["added_rows"], seconds=result["elapsed_seconds"],
                              **{"restart_"+k: v for k,v in result["restart_delta"].items()},
                              CL=last["history"]["CL"], CD=last["history"]["CD"], CMy=last["history"]["CMy"],
                              pressure_CD=last["pressure"]["CD"], friction_CD=last["friction"]["CD"],
                              delta_counts=1e4*(last["history"]["CD"]-first["history"]["CD"]),
                              delta_pressure_counts=1e4*(last["pressure"]["CD"]-first["pressure"]["CD"]),
                              delta_CMy=last["history"]["CMy"]-first["history"]["CMy"],
                              max_load_delta=last["max_absolute_difference"], density_drop=result["density_drop"],
                              marker_net_kg_s=result["marker_mass"]["final"]["net"],
                              estimated_imbalance=result["boundary_balance"]["imbalance_fraction"],
                              passed_sections=result["passed_sections"]))
        for sec in result["sections"]:
            x, ref, cp = max(sec["taps"], key=lambda t: abs(t[2]-t[1]))
            sections.append(dict(variant=name, eta=sec["eta"], side=sec["side"], samples=sec["samples"],
                                 coverage=sec["coverage"], rmse=sec["rmse"], peak=sec["peak"], worst_x=x,
                                 tunnel=ref, su2=cp, passed=sec["passed"]))
        a, b = [parse_su2_history(path/"history.csv", dimension=3) for path in (parent, root)]
        cd, pitch = a.drags+b.drags, a.pitching_moments+b.pitching_moments
        traces[name] = cd, pitch
        for n in sorted({*range(900, TARGET+1, 25), BASE, BASE+1}):
            samples.append(dict(variant=name, sample=n, CD=cd[n-1], CMy=pitch[n-1]))
    if len({row["config_sha256"] for row in summaries}) != 1:
        raise ValueError("Mixed continuation controls")
    folder = fresh(folder)
    for name, rows in (("continuations", summaries), ("tail-windows", windows),
                       ("extended-sections", sections), ("history-samples", samples)):
        save(folder, name+".csv", rows)
    plot(folder, traces)


def plot(folder, traces):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    names = ("Control · 3.975 mm", "First · 2.580 mm", "Second · 1.395 mm")
    colors = ("#39516a", "#bd5316", "#00776e")
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 6.1), dpi=150)
    fig.subplots_adjust(left=.095, right=.97, top=.79, bottom=.12, hspace=.4, wspace=.28)
    fig.text(.095, .93, "ONERA M6   /   Drag and pitching moment after the native stop",
             fontsize=16, weight="bold", color="#19324a")
    fig.text(.095, .88, "Differences from the control at sample 1,800. Spacing is the median edge in the inboard target.",
             fontsize=10, color="#41596b")
    for i, (ylabel, factor) in enumerate((("Total drag change (counts)", 1e4), ("Pitch change (10⁻⁶)", 1e6))):
        for j, start in enumerate((900, BASE)):
            ax = axes[i, j]
            ax.grid(axis="y", color="#dce4e9", linewidth=.8)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.tick_params(length=0, pad=5, labelsize=9)
            if j == 0:
                ax.axvline(BASE, ls="--", lw=1, color="#71808e")
                ax.set_ylabel(ylabel, fontsize=10)
            if i == 1:
                ax.set_xlabel("Cumulative samples")
            if i == 0:
                ax.set_title(("Approach to stop and restart", "Continuation only")[j], loc="left", fontsize=11)
            for (name, series), color, label in zip(traces.items(), colors, names, strict=True):
                values = [(v-traces[CONTROL][i][-1])*factor for v in series[i][start-1:]]
                ax.plot(range(start, TARGET+1), values, color=color, lw=1.6, label=label)
            ax.set_xlim(start, TARGET)
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.98, .87),
               frameon=False, ncol=3, fontsize=9)
    fig.savefig(folder/"loads.png")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    compare(args.runs, args.output)
