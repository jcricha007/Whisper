"""Trace public pressure records without substituting or reordering any tap."""
import argparse
import csv
from decimal import Decimal
from pathlib import Path
import re

from whisper.qualification.m6_registration import experiments
from whisper.qualification.su2_m6 import TAPS


def inventory(root):
    # experiments checks the pinned bytes and station/tap identity of all copies.
    folder = root/"registration-inputs"
    paths = {2308: root/"inputs"/TAPS, 2565: folder/"case_2565.dat"}
    rows = experiments(paths[2308], folder)
    shapes = (34, 34, 34, 34, 45, 45, 45)
    headers = []
    for test, path in paths.items():
        lines = [s for s in path.read_text(encoding="ascii").splitlines() if s.startswith("ZONE")]
        for station, (line, count) in enumerate(zip(lines, shapes, strict=True), start=1):
            run, mach, alpha, reynolds, number, size = re.fullmatch(
                r'ZONE T=",Run=\s*(\d+), Mach=\s*([.\d]+), Alpha=\s*([.\d]+), '
                r'Re=\s*([.\d]+)x10\*\*6, Section (\d+)", I=\s*(\d+), F=POINT', line).groups()
            if int(size) != count or int(number) != station:
                raise ValueError("Unexpected station order or count")
            headers.append(dict(file_test=test, zone_run=run, mach=mach, alpha_deg=alpha,
                                Re_million=reynolds, station=station, taps=count))
    stations, pairs = [], []
    for station, (eta, count) in enumerate(zip((.2,.44,.65,.8,.9,.96,.99), shapes, strict=True), start=1):
        taps = {r["tap"]: r for r in rows if r["eta"] == eta}
        if set(taps) != set(range(1, count+1)):
            raise ValueError("Incomplete tap identifiers")
        delta = [abs(Decimal(str(r["cp2308"]))-Decimal(str(r["nasa_cp"]))) for r in taps.values()]
        stations.append(dict(station=station, eta=eta, count=count, max_cp_2308_delta=max(delta),
                             outside_half_increment=sum(d > Decimal(".0005") for d in delta)))
        if station < 5:
            continue
        for test in paths:
            field = f"cp{test}"
            drop = taps[1][field]-taps[44][field]
            for a,b in ((1,45),(45,44),(44,43),(5,4),(11,10)):
                split = taps[a][field]-taps[b][field]
                pairs.append(dict(test=test, station=station, eta=eta, first=a, second=b,
                                  x1=taps[a]["x"], x2=taps[b]["x"], cp1=taps[a][field],
                                  cp2=taps[b][field], difference=split,
                                  fraction_1_to_44=split/drop if a in (1,45) else ""))
    return {"headers": headers, "rounding": stations, "port-intervals": pairs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    tables = inventory(args.study)
    args.output.mkdir(exist_ok=False)
    for name, rows in tables.items():
        with (args.output/f"{name}.csv").open("x", newline="", encoding="ascii") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
