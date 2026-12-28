"""Derive face/iteration evidence from the pinned SU2 RANS output layout."""

import csv
import io
import math
from bisect import bisect_left

from .review import number

MAX_FIELD_BYTES = 64 * 1024**2
STATION_M = 0.97008
RESIDUALS = ("rms[Rho]", "rms[RhoU]", "rms[RhoV]", "rms[RhoE]", "rms[nu]")


def csv_text(columns, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(columns)
    writer.writerows(rows)
    return stream.getvalue()


def read_fields(path, points, ni, *, surface):
    """Accept only the solver's ASCII point fields with the submitted connectivity."""
    if not path.is_file() or path.stat().st_size > MAX_FIELD_BYTES:
        raise ValueError("Missing or oversized SU2 field: " + path.name)
    count = len(points)
    cell_size = 2 if surface else 4
    cells = (
        [(i, i + 1) for i in range(count - 1)]
        if surface
        else [
            (j * ni + i, j * ni + i + 1, (j + 1) * ni + i + 1, (j + 1) * ni + i)
            for j in range(count // ni - 1)
            for i in range(ni - 1)
        ]
    )
    wanted = (
        {"Y_Plus", "Skin_Friction_Coefficient", "Laminar_Viscosity", "Density"}
        if surface
        else {"Velocity"}
    )
    arrays = {}
    with path.open(encoding="ascii") as file:
        header = [file.readline().strip() for _ in range(4)]
        if not header[0].startswith("# vtk DataFile") or header[2:] != [
            "ASCII",
            "DATASET UNSTRUCTURED_GRID",
        ]:
            raise ValueError("Expected a legacy ASCII SU2 unstructured grid.")
        tokens = (token for line in file for token in line.split())

        def take():
            try:
                return next(tokens)
            except StopIteration as exc:
                raise ValueError("Truncated native field: " + path.name) from exc

        def expect(*values):
            for value in values:
                if take() != str(value):
                    raise ValueError(f"{path.name}: expected {value} in submitted grid topology.")

        expect("POINTS", count, "double")
        for x, y in points:
            for expected in (x, y, 0.0):
                if not math.isclose(number(take()), expected, abs_tol=1e-14, rel_tol=7e-7):
                    raise ValueError("Native field point does not match the submitted grid.")
        expect("CELLS", len(cells), len(cells) * (cell_size + 1))
        for cell in cells:
            expect(cell_size, *cell)
        expect("CELL_TYPES", len(cells))
        for _ in cells:
            expect(3 if surface else 9)
        expect("POINT_DATA", count)
        for kind in tokens:
            name = take()
            if kind == "SCALARS":
                expect("double", 1, "LOOKUP_TABLE", "default")
                width = 1
            elif kind == "VECTORS":
                expect("double")
                width = 3
            else:
                raise ValueError("Unexpected native array type: " + kind)
            if name in wanted:
                expected_width = 3 if name in ("Velocity", "Skin_Friction_Coefficient") else 1
                if name in arrays or width != expected_width:
                    raise ValueError("Duplicate or incorrectly sized native array: " + name)
                arrays[name] = [number(take()) for _ in range(count * width)]
            else:
                for _ in range(count * width):
                    take()
    if arrays.keys() != wanted:
        raise ValueError("Missing required native fields: " + str(wanted - arrays.keys()))
    return arrays


def history_export(path):
    if path.stat().st_size > MAX_FIELD_BYTES:
        raise ValueError("Native history exceeds the supported size.")
    rows = []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, skipinitialspace=True)
        columns = [name.strip() for name in reader.fieldnames or []]
        reader.fieldnames = columns
        flows = ["Avg_Massflow(" + patch + ")" for patch in ("inlet", "top", "outlet")]
        required = {"Inner_Iter", "CD", *RESIDUALS, *flows}
        if len(set(columns)) != len(columns) or not required.issubset(columns):
            raise ValueError("SU2 history is missing a required equation, force or boundary flux.")
        last_iteration = -1
        for row in reader:
            iteration = int(row["Inner_Iter"])
            if iteration != last_iteration + 1 or iteration >= 20000 or None in row:
                raise ValueError("Incomplete or out-of-order native iteration history.")
            last_iteration = iteration
            # The initial uniform state is the initialization, before the first update.
            if iteration == 0:
                continue
            logmax = max(number(row[col]) for col in RESIDUALS)
            if logmax > 100:
                raise ValueError("Divergent native equation residual.")
            flux = [number(row[col]) for col in flows]
            # SU2 reports signed inward mass flow at each open marker.
            incoming = math.fsum(f for f in flux if f > 0)
            if incoming <= 0:
                raise ValueError("Cannot normalize mass imbalance without inlet flow.")
            rows.append((iteration, 10**logmax, number(row["CD"]), abs(math.fsum(flux)) / incoming))
    if len(rows) < 40:
        raise ValueError("Native history needs at least 40 post-initialization samples.")
    return csv_text(["iteration", "residual_norm", "qoi", "mass_imbalance_fraction"], rows)


def field_exports(folder, points, first):
    ni, nj = len(points[0]), len(points)
    wall_points = points[0][first:]
    wall = read_fields(folder / "wall.vtk", wall_points, ni, surface=True)
    volume = read_fields(folder / "field.vtk", [p for row in points for p in row], ni, surface=False)
    yplus = wall["Y_Plus"]
    if min(yplus) < 0 or min(wall["Density"]) <= 0 or min(wall["Laminar_Viscosity"]) <= 0:
        raise ValueError("Invalid wall resolution or fluid properties.")
    cf = wall["Skin_Friction_Coefficient"][::3]
    inventory, samples, cf_curve = [], [], []
    for k, (a, b) in enumerate(zip(wall_points, wall_points[1:])):
        i = k + first
        key = ("viscous_solid", f"structured:{i}:{i + 1}")
        x = (a[0] + b[0]) / 2
        inventory.append((*key, math.dist(a, b), x / 2, 0.0))
        height = (points[1][i][1] - a[1] + points[1][i + 1][1] - b[1]) / 2
        samples.append((*key, (yplus[k] + yplus[k + 1]) / 2, height, nj - 1))
        cf_curve.append((x, (cf[k] + cf[k + 1]) / 2))
    # Interpolate to the published station rather than rounding the actual grid node.
    idx = bisect_left([p[0] for p in points[0]], STATION_M)
    left, right = idx - 1, idx
    if left < first or right >= ni:
        raise ValueError("Missing native points on either side of the reference station.")
    fraction = (STATION_M - points[0][left][0]) / (points[0][right][0] - points[0][left][0])

    def interp(a, b):
        return a + (b - a) * fraction

    def wall_value(values):
        return interp(values[left - first], values[right - first])

    # FREESTREAM_VEL_EQ_ONE: rho_inf=U_inf=1, tau_w,x = Cf_x/2.
    rho, mu, cf_x = (wall_value(values) for values in (wall["Density"], wall["Laminar_Viscosity"], cf))
    if cf_x <= 0:
        raise ValueError("Positive streamwise shear is required for this plate station.")
    u_tau = math.sqrt(cf_x / (2 * rho))
    profile = []
    for j in range(1, nj):
        y = interp(points[j][left][1], points[j][right][1])
        u = interp(volume["Velocity"][(j * ni + left) * 3], volume["Velocity"][(j * ni + right) * 3])
        profile.append((y * u_tau * rho / mu, u / u_tau))
    return {
        "inventory.csv": csv_text(["patch", "face_id", "area_m2", "x_over_l", "eta"], inventory),
        "samples.csv": csv_text(
            [
                "patch",
                "face_id",
                "y_plus",
                "first_cell_height_m",
                "wall_normal_cells_to_opposite_boundary",
            ],
            samples,
        ),
        "cf.csv": csv_text(["coordinate", "value"], cf_curve),
        "uplus.csv": csv_text(["coordinate", "value"], profile),
    }
