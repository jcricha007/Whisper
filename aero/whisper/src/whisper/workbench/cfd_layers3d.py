"""CAD fluid orientation, requested layer heights and SU2 element counts."""
from collections import Counter
import math


def layer_heights(first: float, count: int, growth: float, total: float, *, unit="m") -> list[float]:
    """Cumulative heights in the supplied unit; total must match the layer sum."""
    if not all(math.isfinite(value) and value > 0 for value in (first, growth, total)):
        raise ValueError("Prism first height, growth and total thickness must be finite and positive.")
    if isinstance(count, bool) or not isinstance(count, int) or count < 1:
        raise ValueError("Prism layer count must be a positive integer.")
    if growth <= 0:
        raise ValueError("Prism growth must be positive.")
    heights, accumulated = [], 0.0
    for index in range(count):
        accumulated += first * growth ** index
        heights.append(accumulated)
    if not math.isfinite(accumulated) or not math.isclose(accumulated, total, rel_tol=1e-6, abs_tol=1e-12):
        raise ValueError(f"Prism total thickness must equal first height × geometric layer sum: {accumulated:.12g} {unit}.")
    return heights


def orient_fluid_boundary(gmsh, volumes):
    """Request native orientation; the builder also reconciles CAD face winding."""
    for volume in volumes:
        gmsh.model.mesh.setOutwardOrientation(volume)
    return {"direction_method": "Gmsh native surface mesh with reconciled fluid-shell winding and adaptive columns"}


def su2_cell_counts(path):
    """Count exported SU2 VTK cell types, independently of Gmsh cell arrays."""
    counts = Counter()
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip().startswith("NELEM="):
                cells = int(line.split("=", 1)[1])
                for _ in range(cells):
                    counts[int(next(stream).split()[0])] += 1
                return dict(counts)
    raise ValueError("Exported SU2 mesh has no volume cells.")
