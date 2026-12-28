"""Read solver tables and ASCII wall distributions without changing the output."""

from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass
import math
from pathlib import Path
from statistics import fmean, pstdev
from typing import Sequence


SAMPLE_AXIS = "Sample (file order)"
COMPUTED_EFFICIENCY = "L/D (computed)"
CHORD_AXIS = "Chord position (x/c)"
LIFT_NEWTONS = "Lift (N)"
DRAG_NEWTONS = "Drag (N)"


def normalized(name: str) -> str:
    return "".join(character for character in name.lower() if character.isalnum())


def is_y_plus(name: str) -> bool:
    # Plain coordinate "y" must never be confused with "y+".
    return normalized(name) == "yplus" or name.lower().replace(" ", "") == "y+"


@dataclass(frozen=True)
class ResultTable:
    path: Path
    headers: tuple[str, ...]
    rows: tuple[tuple[str, ...], ...]
    numeric: dict[str, tuple[float, ...]]
    warnings: tuple[str, ...] = ()
    source_paths: tuple[Path, ...] = ()
    attempt_sha256: str | None = None

    def column(self, *aliases: str) -> str | None:
        wanted = {normalized(alias) for alias in aliases}
        return next((name for name in self.numeric if normalized(name) in wanted), None)

    @property
    def y_plus(self) -> str | None:
        return next((name for name in self.numeric if is_y_plus(name)), None)

    @property
    def spatial(self) -> bool:
        return (self.y_plus is not None and self.column("x", "CoordinateX", "CoordX") is not None
                and self.column("Inner_Iter", "Time_Iter", "Iter", "Iteration", "Outer_Iter") is None)

    def chord_extent(self) -> tuple[float, float]:
        """Default origin/span from surface X extent, overridable for other geometry."""
        name = self.column("x", "CoordinateX", "CoordX")
        values = [v for v in self.numeric[name] if math.isfinite(v)] if name else []
        if not values or max(values) <= min(values):
            raise ValueError("Chord plotting needs surface x coordinates with a nonzero span.")
        return min(values), max(values) - min(values)

    def chord_positions(self, origin: float, chord: float) -> tuple[float, ...]:
        if not math.isfinite(origin) or not math.isfinite(chord) or chord <= 0:
            raise ValueError("Enter a finite leading-edge x and a positive chord length in mesh units.")
        name = self.column("x", "CoordinateX", "CoordX")
        if name is None:
            raise ValueError("Chord plotting needs surface x coordinates.")
        return tuple((x - origin) / chord for x in self.numeric[name])

    @property
    def transient(self) -> bool:
        name = self.column("Time_Iter")
        return name is not None and len(set(self.numeric[name])) > 1

    def indices(self, endpoints: bool = False) -> list[int]:
        """Last written row of each contiguous physical step, preserving restarts."""
        count = len(self.rows)
        step = self.column("Time_Iter")
        if not endpoints or not self.transient or step is None:
            return list(range(count))
        values = self.numeric[step]
        return [i for i in range(count) if i == count - 1 or values[i] != values[i + 1]]

    def default_axis(self, indices: Sequence[int]) -> str:
        if self.spatial:
            try:
                self.chord_extent()
                return CHORD_AXIS
            except ValueError:
                return self.column("x", "CoordinateX", "CoordX") or SAMPLE_AXIS
        aliases = (("Cur_Time", "Time", "Time_Iter") if self.transient else
                   ("Inner_Iter", "Iteration", "Iter", "Outer_Iter"))
        for alias in aliases:
            name = self.column(alias)
            if name is None:
                continue
            values = [self.numeric[name][i] for i in indices]
            if len(values) > 1 and all(math.isfinite(v) for v in values) and all(
                right > left for left, right in zip(values, values[1:])
            ):
                return name
        return SAMPLE_AXIS

    def groups(self) -> dict[str, list[str]]:
        names = list(self.numeric)
        groups = {
            "Wall y+": [n for n in names if is_y_plus(n)],
            "Lift and drag": [n for n in names if n in {LIFT_NEWTONS, DRAG_NEWTONS}],
            "Lift and drag coefficients": [n for n in names if normalized(n) in {"cl", "cd", "lift", "drag", "tavgcl", "tavgcd"}],
            "Residuals": [n for n in names if normalized(n).startswith(("rms", "maxres", "bgs"))],
            "Moments": [n for n in names if normalized(n).startswith(("cm", "tavgcm"))],
            "Force components": [n for n in names if normalized(n) in {"cfx", "cfy", "cfz", "csf"}],
            "Efficiency and buffet": [n for n in names if normalized(n) in {"ceff", "buffet"} or n == COMPUTED_EFFICIENCY],
        }
        if not groups["Lift and drag"]:
            groups["Lift and drag"] = groups.pop("Lift and drag coefficients")
        return {name: columns for name, columns in groups.items() if columns}


def _number(value: str) -> float:
    return float(value.strip().replace("D", "E").replace("d", "e"))


def force_config_stamp(path):
    """Bounded content dependency, including added/deleted cfg files.

    Metadata alone can collide on rapid same-size rewrites on Windows.
    Hash the same bounded, non-link inputs admitted by matching_force_config.
    """
    import hashlib
    import stat
    from ..captured_project_setup import _read
    from itertools import islice
    candidates = list(islice(path.parent.glob("*.cfg"), 65))
    if len(candidates) > 64:
        return ("configuration_count_exceeded",)
    result = []
    for candidate in sorted(candidates):
        try:
            info = candidate.lstat()  # Never follow a configuration link for cache checks.
            stamp = (info.st_dev, info.st_ino, info.st_mode, info.st_size,
                     info.st_mtime_ns, info.st_ctime_ns)
            if not stat.S_ISREG(info.st_mode) or info.st_size > 1024 * 1024:
                stamp += ("not_bounded_regular_file",)
            else:
                stamp += (hashlib.sha256(_read(candidate, 1024 * 1024)).hexdigest(),)
        except (OSError, ValueError):
            stamp = ("unreadable",)
        result.append((candidate.name, stamp))
    return tuple(result)


def matching_force_config(path):
    """Infer only a unique local, bounded matching cfg; never prefer one ambiguity."""
    from itertools import islice
    from ..captured_project_setup import _read
    from .cfd_study_live import parse_force_config
    candidates = list(islice(path.parent.glob("*.cfg"), 65))
    if len(candidates) > 64:
        return None, "configuration discovery exceeds 64 files."
    matches = []
    for candidate in candidates:
        try:
            config = parse_force_config(_read(candidate, 1024 * 1024).decode("utf-8-sig"))
        except (OSError, ValueError, UnicodeError):
            return None, "unreadable, duplicate or malformed adjacent configuration; select an explicit reviewed configuration."
        history = config.get("CONV_FILENAME", "history").strip('"')
        if history == path.stem:
            matches.append(config)
    if len(matches) == 1:
        return matches[0], None
    return None, "multiple matching case configurations." if matches else None


def _attempt_pin(path):
    if path.parts[-2:] != ("native_case", "history.csv"):
        return None
    try:
        receipts = [path.parents[1] / name for name in ("execution.json", "receipt.json")
                    if (path.parents[1] / name).is_file()]
        if len(receipts) != 1 or receipts[0].is_symlink():
            return None
        with receipts[0].open("rb") as stream:
            raw = stream.read(2 * 1024 * 1024 + 1)
        return hashlib.sha256(raw).hexdigest() if len(raw) <= 2 * 1024 * 1024 else None
    except OSError:
        return None


def read_result_table(path: Path, *, config=None) -> ResultTable:
    """Accept padded SU2 CSV headers, TSV, repeated headers, and partial writes.

    Invalid numbers remain NaN at their original positions so a diverged or
    missing sample is never silently replaced with an earlier valid result.
    """
    path = path.expanduser().resolve()
    if path.suffix.lower() == ".vtk":
        return read_surface_y_plus(path)
    if path.suffix.lower() == ".vtu":
        from .cfd_wall_vtu import read_vtu_wall_y_plus
        return read_vtu_wall_y_plus(path)
    pin = _attempt_pin(path)
    skipped = repeated = 0
    with path.open(encoding="utf-8-sig", newline="") as stream:
        first = stream.readline()
        if not first.strip():
            raise ValueError("The table is empty or has no header.")
        delimiter = "\t" if "\t" in first else (";" if ";" in first and "," not in first else ",")
        stream.seek(0)
        reader = csv.reader(stream, delimiter=delimiter, skipinitialspace=True)
        headers = tuple(field.strip().strip('"').strip() for field in next(reader))
        if not all(headers) or len(set(headers)) != len(headers):
            raise ValueError("The table needs nonempty, unique column names.")
        rows = []
        header_names = {normalized(name) for name in headers}
        try:
            for fields in reader:
                if not fields or not any(field.strip() for field in fields):
                    continue
                cleaned = tuple(field.strip().strip('"').strip() for field in fields)
                if cleaned == headers:
                    repeated += 1
                elif any(normalized(value) in header_names for value in cleaned):
                    raise ValueError("Changed or ambiguous history header; reload a single consistent history segment.")
                elif len(cleaned) != len(headers):
                    skipped += 1
                else:
                    rows.append(cleaned)
        except csv.Error as exc:
            raise ValueError(f"Unable to read the table: {exc}") from exc
    if not rows:
        raise ValueError("The table has no complete data rows yet.")
    numeric: dict[str, tuple[float, ...]] = {}
    invalid = 0
    for index, name in enumerate(headers):
        values = []
        recognized = is_y_plus(name)
        for row in rows:
            try:
                value = _number(row[index])
                recognized = True
            except ValueError:
                value = math.nan
            values.append(value if math.isfinite(value) and (not is_y_plus(name) or value >= 0) else math.nan)
        if recognized:
            numeric[name] = tuple(values)
            invalid += sum(not math.isfinite(value) for value in numeric[name])
    if not numeric:
        raise ValueError("No numeric columns were found in this table.")
    warnings = []
    if skipped:
        warnings.append(f"Skipped {skipped} incomplete or malformed row(s).")
    if repeated:
        warnings.append(f"Skipped {repeated} repeated header(s).")
    if invalid:
        warnings.append(f"{invalid} missing, invalid, or nonfinite numeric value(s); shown as gaps / unavailable.")
    table = ResultTable(path, headers, tuple(rows), numeric, tuple(warnings),
                        attempt_sha256=pin if pin and pin == _attempt_pin(path) else None)
    lift, drag = table.column("CL", "Lift"), table.column("CD", "Drag")
    if lift and drag and COMPUTED_EFFICIENCY not in numeric:
        numeric[COMPUTED_EFFICIENCY] = tuple(
            cl / cd if math.isfinite(cl) and math.isfinite(cd) and abs(cd) > 1e-12 else math.nan
            for cl, cd in zip(numeric[lift], numeric[drag])
        )
    # Old histories need no new force columns: recover the same values displayed
    # by the console from their original RefForce and case configuration.
    if lift or drag:
        from .cfd_study_live import dimensional_force, force_reference_multiplier
        if config is None:
            config, reason = matching_force_config(path)
            if reason:
                warnings.append("Lift/drag in newtons unavailable: " + reason)
        multiplier = force_reference_multiplier(config)
        reference = table.column("RefForce")
        unique_force_columns = all(sum(normalized(header) == key for header in headers) <= 1
                                   for key in ("cl", "cd", "refforce"))
        if not unique_force_columns:
            warnings.append("Lift/drag in newtons unavailable: ambiguous force/history columns.")
        if multiplier is not None and reference and unique_force_columns:
            for coefficient, name in ((table.column("CL"), LIFT_NEWTONS), (table.column("CD"), DRAG_NEWTONS)):
                if coefficient and name not in numeric:
                    numeric[name] = tuple(dimensional_force(value, ref, multiplier)
                                          for value, ref in zip(numeric[coefficient], numeric[reference]))
        elif config is not None:
            warnings.append("Lift/drag in newtons unavailable: requires RefForce and supported SI reference scaling.")
        if tuple(warnings) != table.warnings:
            from dataclasses import replace
            table = replace(table, warnings=tuple(warnings))
    return table


def read_surface_y_plus(path: Path) -> ResultTable:
    """Read SU2 legacy ASCII surface point coordinates and its y+ scalar array."""
    def numbers(stream, count):
        values = []
        while len(values) < count:
            line = next(stream)
            values.extend(_number(value) for value in line.split())
        if len(values) != count:
            raise ValueError("Surface array has an inconsistent value count.")
        return values

    points = values = None
    point_count = data_count = 0
    try:
        with path.open(encoding="utf-8-sig") as stream:
            if not next(stream).lower().startswith("# vtk datafile"):
                raise ValueError("Expected a legacy VTK surface file.")
            next(stream)
            if next(stream).strip() != "ASCII":
                raise ValueError("Use SURFACE_PARAVIEW_ASCII output for embedded y+ viewing; binary datasets can be opened in ParaView.")
            for line in stream:
                fields = line.split()
                if not fields:
                    continue
                if fields[0] == "POINTS":
                    point_count = int(fields[1])
                    if point_count < 1:
                        raise ValueError("Surface has no points.")
                    points = numbers(stream, 3 * point_count)
                elif fields[0] == "POINT_DATA":
                    data_count = int(fields[1])
                elif fields[0] == "CELL_TYPES":
                    types = numbers(stream, int(fields[1]))
                    if any(value not in {3, 4, 5, 6, 7, 8, 9, 21, 22, 23} for value in types):
                        raise ValueError("Select a surface dataset for wall y+. Volume cells include interior points and cannot be used for a wall summary.")
                elif fields[0] == "CELL_DATA":
                    # Cell values cannot be paired with point coordinates.
                    break
                elif fields[0] == "SCALARS" and is_y_plus(fields[1]):
                    if data_count != point_count or data_count < 1 or (len(fields) > 3 and fields[3] != "1"):
                        raise ValueError("y+ must have one scalar per surface point.")
                    if not next(stream).strip().startswith("LOOKUP_TABLE"):
                        raise ValueError("Invalid y+ scalar array.")
                    values = numbers(stream, data_count)
                    break
    except (StopIteration, IndexError, UnicodeError) as exc:
        raise ValueError("Surface output is incomplete or unsupported. Reload after SU2 finishes writing it.") from exc
    if points is None or values is None:
        raise ValueError("No point y+ field found. y+ requires a viscous run with Y_PLUS or PRIMITIVE in VOLUME_OUTPUT and SURFACE_PARAVIEW_ASCII output. It is unavailable for Euler runs.")
    if not all(math.isfinite(value) for value in points):
        raise ValueError("Surface coordinates contain invalid values.")
    headers = ("PointID", "x", "y", "z", "Y_Plus")
    numeric = {"PointID": tuple(float(i) for i in range(point_count)),
               **{axis: tuple(points[3 * i + j] for i in range(point_count)) for j, axis in enumerate(("x", "y", "z"))},
               "Y_Plus": tuple(v if math.isfinite(v) and v >= 0 else math.nan for v in values)}
    rows = tuple(tuple(str(numeric[name][i]) for name in headers) for i in range(point_count))
    invalid = sum(not math.isfinite(v) for v in numeric["Y_Plus"])
    warnings = (f"{invalid} invalid y+ point(s); excluded from summaries and shown as gaps.",) if invalid else ()
    return ResultTable(path, headers, rows, numeric, warnings)


def y_plus_summary(table: ResultTable, indices: Sequence[int]) -> tuple[ColumnStats, float, int]:
    """Summarize all selected surface points; no area weighting or convergence claim."""
    name = table.y_plus
    if name is None:
        raise ValueError("The result contains no y+ field.")
    values = table.numeric[name]
    cleaned = tuple(v if math.isfinite(v) and v >= 0 else math.nan for v in values)
    stats = summarize(cleaned, indices, max(1, len(indices)))
    ordered = sorted(cleaned[i] for i in indices if math.isfinite(cleaned[i]))
    percentile = math.nan
    if ordered:
        position = .95 * (len(ordered) - 1)
        lower = int(position)
        percentile = ordered[lower] + (ordered[min(lower + 1, len(ordered) - 1)] - ordered[lower]) * (position - lower)
    return stats, percentile, len(indices) - len(ordered)


@dataclass(frozen=True)
class ColumnStats:
    latest: float
    count: int
    mean: float
    standard_deviation: float
    minimum: float
    maximum: float
    spread: float
    mean_change: float


def summarize(values: Sequence[float], indices: Sequence[int], window: int) -> ColumnStats:
    """Window statistics are sample-weighted; mean change needs two full windows."""
    if window < 1:
        raise ValueError("The statistics window must be at least one sample.")
    selected = [values[i] for i in indices]
    tail = selected[-window:]
    finite = [value for value in tail if math.isfinite(value)]
    previous = selected[-2 * window:-window]
    change = math.nan
    if len(tail) == len(previous) == window and all(math.isfinite(v) for v in (*tail, *previous)):
        change = fmean(tail) - fmean(previous)
    if not finite:
        return ColumnStats(selected[-1] if selected else math.nan, 0, *(math.nan,) * 6)
    return ColumnStats(selected[-1], len(finite), fmean(finite), pstdev(finite),
                       min(finite), max(finite), max(finite) - min(finite), change)


def describe_column(name: str) -> str:
    key = normalized(name)
    if is_y_plus(name):
        return "Dimensionless near-wall distance y+ = y u_tau / nu, written by SU2. Surface means and percentiles weight each point equally, not by area. The appropriate target depends on the turbulence model and wall treatment."
    descriptions = {
        "liftn": "Lift in newtons: CL times the same row's RefForce times the live-console SI multiplier. Includes monitored surfaces; 2D forces use unit span.",
        "dragn": "Drag in newtons: CD times the same row's RefForce times the live-console SI multiplier. Includes monitored surfaces; Euler excludes skin-friction drag.",
        "cl": "Lift coefficient perpendicular to the freestream; dimensionless.",
        "cd": "Drag coefficient along the freestream; dimensionless.",
        "csf": "Side-force coefficient; dimensionless.",
        "ceff": "SU2 lift-to-drag ratio (CL / CD).",
        "refforce": "SU2 reference force scale. Its dimensionalization must be checked before interpreting it as newtons.",
        "buffet": "SU2 buffet sensor; a solver diagnostic, not a measured vibration amplitude.",
        "timeiter": "Physical-time step counter; inner iterations may repeat within each step.",
        "outeriter": "Outer iteration counter.",
        "inneriter": "Inner solver iteration counter; can reset between physical steps or restarts.",
        "curtime": "Physical simulation time, as written by the solver.",
    }
    if name == COMPUTED_EFFICIENCY:
        return "Calculated CL / CD for each row; unavailable when drag is zero or missing."
    if key.startswith("rms"):
        return "SU2 log10 RMS residual, already logarithmic. More negative means smaller; -6 corresponds to 10^-6."
    if key.startswith("cm"):
        return "Moment coefficient about the indicated coordinate axis and configured reference origin. CMz is the usual 2D pitching moment."
    if key.startswith("cf"):
        return "Force coefficient along the indicated mesh coordinate axis; dimensionless."
    if key.startswith("tavg"):
        return "Solver-reported time average. The statistics here separately summarize the selected written samples."
    return descriptions.get(key, "Values and units are those written in the source table.")


def plot_sample_indices(values: Sequence[float], indices: Sequence[int], limit: int = 8000) -> list[int]:
    """Bound rendering cost while preserving bucket endpoints, extrema and gaps.

    Statistics and exports still use every selected row. Returned indices are
    actual source rows, so the chart hover reports recorded values.
    """
    if len(indices) <= limit:
        return list(indices)
    bucket_size = math.ceil(len(indices) / max(1, limit // 5))
    result = []
    for start in range(0, len(indices), bucket_size):
        bucket = indices[start:start + bucket_size]
        finite = [i for i in bucket if math.isfinite(values[i])]
        keep = {bucket[0], bucket[-1]}
        if finite:
            keep.add(min(finite, key=lambda i: values[i]))
            keep.add(max(finite, key=lambda i: values[i]))
        missing = next((i for i in bucket if not math.isfinite(values[i])), None)
        if missing is not None:
            keep.add(missing)
        result.extend(i for i in bucket if i in keep)
    return result


def export_summary(table: ResultTable, path: Path, indices: Sequence[int], window: int) -> None:
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("Column", "Latest", "Valid_samples", "Mean", "Std_dev", "Min", "Max", "Range", "Mean_change", "Window", "Sampling", "P95"))
        sampling = "All surface points (point-weighted)" if table.spatial else ("All written rows" if len(indices) == len(table.rows) else "Last row per physical step")
        for name, values in table.numeric.items():
            stats = summarize(values, indices, len(indices) if table.spatial else window)
            percentile = y_plus_summary(table, indices)[1] if is_y_plus(name) and table.spatial else ""
            writer.writerow((name, stats.latest, stats.count, stats.mean, stats.standard_deviation,
                             stats.minimum, stats.maximum, stats.spread, stats.mean_change, len(indices) if table.spatial else window, sampling, percentile))
