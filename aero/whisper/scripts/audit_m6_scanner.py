"""Compare printed Cp pairs with independent curves. Never modify the scoring data."""
import argparse
import csv
from decimal import Decimal
from pathlib import Path
from statistics import median

import numpy as np

from whisper.qualification.m6_registration import experiments
from whisper.qualification.m6_references import read_surfaces
from whisper.qualification.su2_m6 import TAPS

BASE = Path(__file__).resolve().parents[1] / "validation" / "su2_m6"
PAIRS = [(5, 45, 44), (5, 5, 4), (5, 11, 10), (5, 44, 43), (6, 45, 44), (7, 45, 44)]
SPANS = {5: .90, 6: .96, 7: .99}


def read(path):
    with path.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def printed():
    rows = read(BASE/"tip"/"station5-matrix.csv")
    controls = read(BASE/"tip-core"/"scanner-controls.csv")
    if len(rows) != 30 or len({r["test"] for r in rows}) != 30:
        raise ValueError("Expected thirty distinct AGARD tests")
    for n, (r, c) in enumerate(zip(rows, controls, strict=True), start=2):
        if (any(r[k] != c[k] for k in ("test", "table", "pdf_page"))
                or r["table"] != f"B1-{n}" or int(r["pdf_page"]) != n+332):
            raise ValueError("AGARD page or test mismatch")
        yield {**r, **c}


def statistics(rows):
    for station, a, b in PAIRS:
        left, right = (f"s{station}_cp{t}" for t in (a, b))
        splits = [abs(Decimal(r[left])-Decimal(r[right])) for r in rows if r[left] and r[right]]
        yield dict(section=station, first=a, second=b, readable=len(splits), blank=len(rows)-len(splits),
                   identical=sum(d == 0 for d in splits), le_002=sum(d <= Decimal(".002") for d in splits),
                   minimum=min(splits), median=median(splits), maximum=max(splits))


def comparisons(rows, original, references, taps):
    """Cross-check both digital runs at print precision and evaluate Test 2308."""
    tests = {r["test"]: r for r in rows}
    by_id = {(r["eta"], r["tap"]): r for r in original}
    cases = list(dict.fromkeys(r["variant"] for r in taps))
    if cases != ["cad-series-tip-matched", "cad-series-tip-core-matched"]:
        raise ValueError("Need the outboard fixed-surface pair")
    for station, a, b in PAIRS:
        eta = SPANS[station]
        records = [by_id[eta, t] for t in (a, b)]
        side = "upper" if records[0]["z"] > 0 else "lower"
        x = np.array([r["x"] for r in records])
        if not all((r["z"] > 0) == (side == "upper") for r in records):
            raise ValueError("Mixed surfaces")
        for test in ("2308", "2565"):
            for r in records:
                value = tests[test][f"s{station}_cp{r['tap']}"]
                if abs(float(value)-r["cp"+test]) > .0005001:
                    raise ValueError(f"Printed and digital test {test} differ at {station}, {r['tap']}")
        def delta(key):
            return records[0][key]-records[1][key]

        result = dict(section=station, side=side, first=a, second=b, dx_over_c=abs(x[0]-x[1]),
                      tunnel_2308=delta("cp2308"), tunnel_2565=delta("cp2565"))
        for code, data in references.items():
            curve = data[eta, side]
            if x.min() < curve[0, 0] or x.max() > curve[-1, 0]:
                raise ValueError("Tap outside reference support")
            cp = np.interp(x, curve[:, 0], curve[:, -1])
            result[code] = cp[0]-cp[1]
        for case in cases:
            values = []
            for r in records:
                sample, = [t for t in taps if t["variant"] == case and float(t["eta"]) == eta
                           and t["side"] == side and int(t["tap"]) == r["tap"]]
                if float(sample["experiment"]) != r["cp2308"] or float(sample["x_over_c"]) != r["x"]:
                    raise ValueError("Changed assignment in scored taps")
                values.append(float(sample["su2"]))
            result[case] = values[0]-values[1]
        yield result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("audit", type=Path)
    args = parser.parse_args()
    rows = list(printed())
    original = experiments(args.study/"inputs"/TAPS, args.study/"registration-inputs")
    references = read_surfaces(args.study/"tmr-surface")
    fields = list(comparisons(rows, original, references, read(args.audit/"taps.csv")))
    for name, data in (("scanner-splits", list(statistics(rows))), ("scanner-fields", fields)):
        with (args.audit/f"{name}.csv").open("x", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=data[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(data)


if __name__ == "__main__":
    main()
