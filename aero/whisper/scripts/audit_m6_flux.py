"""Acquire and replay a mass-only continuation of one or more sealed M6 states."""
import argparse
import csv
from pathlib import Path

from whisper.qualification.m6_flux import acquire, audit
from whisper.qualification.capture import fresh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Directory for diagnostic replays")
    parser.add_argument("output", type=Path, help="Fresh report directory")
    parser.add_argument("parents", type=Path, nargs="+")
    parser.add_argument("--sha256", required=True, help="Pinned diagnostic executable digest")
    parser.add_argument("--observer", type=Path, help="Run observer in fresh directories. Omit for offline review.")
    args = parser.parse_args()
    summaries, histories = [], []
    for parent in args.parents:
        root = args.root / parent.name
        if args.observer:
            acquire(parent, root, args.observer, args.sha256)
        report, rows = audit(parent, root, args.sha256)
        summaries.append(report)
        histories.extend(dict(parent=parent.name, variant=report["variant"], **row) for row in rows)
        print(parent.name, "maximum numerical imbalance", report["max_imbalance"],
              "mass check", report["mass_passed"], flush=True)
    target = fresh(args.output)
    for name, data in [("flux-summary", summaries), ("flux-history", histories)]:
        with (target / (name + ".csv")).open("x", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(data[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    main()
