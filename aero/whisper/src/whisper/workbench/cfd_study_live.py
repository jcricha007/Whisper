"""Read completed lines from a running SU2 case without altering its output files."""
from collections import deque
import csv
import math
from pathlib import Path
import re


def parse_force_config(text):
    """Strict inference-only parser; never changes the permissive config editor."""
    if not isinstance(text, str) or len(text) > 1024 * 1024:
        raise ValueError("Force configuration exceeds its text bound.")
    result = {}
    for line in text.splitlines():
        active = line.split("%", 1)[0].strip()
        if not active:
            continue
        if active.count("=") != 1:
            raise ValueError("Ambiguous force configuration assignment.")
        key, value = (part.strip() for part in active.split("=", 1))
        key = key.upper()
        if not re.fullmatch(r"[A-Z][A-Z0-9_]*", key) or not value or key in result:
            raise ValueError("Duplicate or malformed force configuration assignment.")
        result[key] = value
    return result


def force_config_for_monitor(text):
    """Snapshot inference settings from exactly the emitted configuration text."""
    try:
        return parse_force_config(text)
    except ValueError:
        return {}  # Explicit unavailable, never fallback to guessed settings.


def force_reference_multiplier(config):
    """Convert SU2's history RefForce to SI force, without guessing a flow state.

    Compressible DIMENSIONAL runs already write a dimensional RefForce. For
    constant-density incompressible runs, undo INC_NONDIM's pressure scale.
    Unknown units/scales deliberately leave dimensional forces unavailable.
    """
    if not isinstance(config, dict) or not config or any(not isinstance(k, str) or not isinstance(v, str) for k, v in config.items()) or config.get("SYSTEM_MEASUREMENTS", "SI") != "SI":
        return None
    if any(key != key.upper() for key in config) or len({key.upper() for key in config}) != len(config):
        return None
    solver = config.get("SOLVER", "")
    if solver in {"EULER", "NAVIER_STOKES", "RANS"}:
        return 1.0 if config.get("REF_DIMENSIONALIZATION", "DIMENSIONAL") == "DIMENSIONAL" else None
    if solver in {"INC_EULER", "INC_NAVIER_STOKES", "INC_RANS"}:
        if config.get("FLUID_MODEL", "CONSTANT_DENSITY") != "CONSTANT_DENSITY":
            return None
        mode = config.get("INC_NONDIM", "INITIAL_VALUES")
        try:
            if mode == "DIMENSIONAL":
                return 1.0
            if mode == "INITIAL_VALUES":
                if config.get("FLUID_MODEL", "CONSTANT_DENSITY") != "CONSTANT_DENSITY":
                    return None
                density = float(config.get("INC_DENSITY_INIT", "1.2886"))
                velocity = config.get("INC_VELOCITY_INIT", "(1, 0, 0)")
                if not re.fullmatch(r"\(.*\)", velocity.strip()):
                    return None
                components = [float(value) for value in velocity.strip()[1:-1].replace(",", " ").split()]
                if len(components) not in {2, 3}:
                    return None
                speed_squared = sum(value * value for value in components)
            elif mode == "REFERENCE_VALUES":
                density = float(config.get("INC_DENSITY_REF", "1"))
                speed = float(config.get("INC_VELOCITY_REF", "1"))
                if not math.isfinite(speed) or speed <= 0:
                    return None
                speed_squared = speed ** 2
            else:
                return None
            scale = density * speed_squared
            return scale if math.isfinite(scale) and density > 0 and scale > 0 else None
        except (ValueError, OverflowError):
            return None
    return None


def dimensional_force(coefficient, reference, multiplier):
    """Use the matching history row's reference scale, as in the live console."""
    if multiplier is None or not math.isfinite(multiplier) or multiplier <= 0 or not math.isfinite(reference) or reference <= 0:
        return math.nan
    value = coefficient * reference * multiplier
    return value if math.isfinite(value) else math.nan


class _SolverConsole:
    """Keep numerical screen rows continuous while retaining the raw log on disk."""

    def __init__(self, *, transient=False):
        self.column = None
        self.header = None
        self.offset = 0
        self.last_local = -1
        self.last_global = -1
        self.transient = transient

    def _iteration(self, local):
        # Also handles older logs which predate explicit continuation markers.
        if local <= self.last_local:
            self.offset = self.last_global + 1
        self.last_local = local
        self.last_global = local + self.offset
        return self.last_global

    def filter(self, text):
        output = []
        for line in text.splitlines():
            if line.startswith("% WHISPER_ITERATION_OFFSET="):
                self.offset = int(line.split("=", 1)[1])
                self.last_local = -1
                continue
            fields = line.split("|")
            names = [field.strip() for field in fields]
            if "Inner_Iter" in names:
                self.column = names.index("Inner_Iter")
                if self.header != names:
                    self.header = names
                    output.append(line)
                continue
            if self.column is not None and len(fields) == len(self.header):
                try:
                    local = int(fields[self.column].strip())
                except ValueError:
                    pass
                else:
                    if not self.transient:
                        fields[self.column] = str(self._iteration(local)).rjust(len(fields[self.column]))
                    output.append("|".join(fields))
                    continue
            plain = re.match(r"^(Iteration\s+)(\d+)(.*)$", line)
            if plain:
                output.append(f"{plain[1]}{self._iteration(int(plain[2]))}{plain[3]}")
            elif re.search(r"\b(warning|error|failed|diverged|nan|fatal)\b", line, re.IGNORECASE):
                output.append(line)
        return "".join(line + "\n" for line in output)


class LiveSolverFiles:
    """Incremental, bounded reads; incomplete CSV records wait for the next poll."""
    def __init__(self, directory: Path, max_points: int = 5000, *, numerical_console: bool = False,
                 transient: bool = False, history_filename="history.csv", fresh_history=False, config=None,
                 capsule=False):
        self.directory = directory
        self.history_filename = str(history_filename)
        self.logs = ("../stdout.log", "../stderr.log") if capsule else ("solver.log",)
        self.offsets = dict.fromkeys((*self.logs, self.history_filename), 0)
        self.catching_up = False
        self.pending = {name: b"" for name in self.offsets}
        self.previous_files = {name: self._stamp(name) for name in self.offsets} if fresh_history else {}
        self.header = None
        self.rows = deque(maxlen=max_points)
        self.row_number = 0
        self.transient = transient
        self.console = _SolverConsole(transient=transient) if numerical_console else None
        self.force_multiplier = force_reference_multiplier(config)
        self.force_console = numerical_console and self.force_multiplier is not None
        self.force_header = None
        self.header_error = None
        self.invalid_sample = False

    def _stamp(self, name):
        try:
            info = (self.directory / name).stat()
            return info.st_mtime_ns, info.st_size, info.st_ino
        except OSError:
            return None

    def _lines(self, name):
        path = self.directory / name
        if self.previous_files.get(name) is not None:
            if self._stamp(name) == self.previous_files[name]:
                return ""
            self.previous_files.pop(name)
        try:
            with path.open("rb") as stream:
                size = path.stat().st_size
                if size < self.offsets[name]:
                    self.offsets[name] = 0
                    self.pending[name] = b""
                    if name == self.logs[0] and self.console is not None:
                        self.console = _SolverConsole(transient=self.transient)
                    if name == self.history_filename:
                        self.header = None
                        self.rows.clear()
                        self.row_number = 0
                        self.force_header = None
                        self.invalid_sample = False
                stream.seek(self.offsets[name])
                chunk = stream.read(65536)
                self.offsets[name] = stream.tell()
                self.catching_up |= self.offsets[name] < size
        except OSError:
            return ""
        complete, separator, self.pending[name] = (self.pending[name] + chunk).rpartition(b"\n")
        if not separator:
            self.pending[name] = complete + self.pending[name]
            return ""
        return (complete + separator).decode("utf-8", errors="replace").replace("\r\n", "\n")

    def poll(self):
        self.catching_up = False
        log = "".join(self._lines(name) for name in self.logs)
        if self.console is not None:
            log = self.console.filter(log)
        # Dimensional console rows come from the same history record as RefForce,
        # avoiding mismatched scales/iterations and rounded screen coefficients.
        if self.force_console:
            log = "".join(line + "\n" for line in log.splitlines() if not line.lstrip().startswith("|"))
        force_lines = []
        changed = False
        for line in self._lines(self.history_filename).splitlines():
            if self.history_filename.lower().endswith(".dat"):
                if re.match(r"\s*(TITLE|ZONE)\s*=", line, re.IGNORECASE):
                    continue
                if re.match(r"\s*VARIABLES\s*=", line, re.IGNORECASE):
                    line = line.split("=", 1)[1].strip().rstrip("\\").strip()
                    if not line:
                        continue
                elif self.header is not None:
                    line = ",".join(line.replace(",", " ").split())
            try:
                # SU2 pads quoted header names with spaces before the comma.
                fields = next(csv.reader([line.lstrip("\ufeff")], skipinitialspace=True))
            except csv.Error:
                continue
            if not fields:
                continue
            names = ["".join(c for c in field.lower() if c.isalnum()) for field in fields]
            if self.header_error is not None:
                continue
            if self.header is None:
                self.header = names
                if not all(names) or len(set(names)) != len(names):
                    self.header_error = "Ambiguous history header; force inference stopped."
                    self.force_multiplier = None
                    self.force_console = False
                continue
            if names == self.header:
                continue
            if any(name in self.header for name in names):
                self.header_error = "Changed history header; force inference stopped."
                self.rows.clear()
                self.force_multiplier = None
                self.force_console = False
                changed = True
                continue
            if len(fields) != len(self.header):
                continue
            try:
                row = {key: float(value) for key, value in zip(self.header, fields)
                       if key in {"timeiter", "curtime", "inneriter", "iteration", "iter", "cl", "cd", "cmz", "cm"}
                       or key.startswith(("rms", "tavg"))}
                if not row:
                    continue
                if not all(math.isfinite(value) for value in row.values()):
                    self.invalid_sample = True
                    continue
            except ValueError:
                continue
            row["iteration"] = (row.get("timeiter", self.row_number) if self.transient else
                                row.get("inneriter", row.get("iteration", row.get("iter", self.row_number))))
            try:
                reference = float(fields[self.header.index("refforce")])
            except (ValueError, IndexError):
                reference = math.nan
            unique_force_columns = all(self.header.count(key) <= 1 for key in ("cl", "cd", "refforce"))
            if unique_force_columns and self.force_multiplier is not None and math.isfinite(reference) and reference > 0:
                for coefficient, force in (("cl", "lift_n"), ("cd", "drag_n")):
                    value = dimensional_force(row.get(coefficient, math.nan), reference, self.force_multiplier)
                    if math.isfinite(value):
                        row[force] = value
            if self.force_console:
                columns = [("Inner_Iter", "inneriter" if "inneriter" in row else "iteration")]
                if self.transient:
                    columns.insert(0, ("Time_Iter", "timeiter"))
                columns += [("CL", "cl"), ("CD", "cd"), ("L (N)", "lift_n"), ("D (N)", "drag_n")]
                columns += [(name, name) for name in row if name.startswith("rms")]
                header = "|" + "|".join(f"{label:>15}" for label, key in columns) + "|"
                if self.force_header != header:
                    force_lines.append(header + "\n")
                    self.force_header = header
                force_lines.append("|" + "|".join(f"{row[key]:>15.9g}" if key in row else f"{'n/a':>15}"
                                                    for label, key in columns) + "|\n")
            self.rows.append(row)
            self.invalid_sample = False
            self.row_number += 1
            changed = True
        return log + "".join(force_lines), changed
