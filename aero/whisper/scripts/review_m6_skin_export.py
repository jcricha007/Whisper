"""Recheck the pinned MSH 2.2 main-skin exports with VTK in bounded batches."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import runpy

import numpy as np

CHECK = runpy.run_path(str(Path(__file__).with_name("check_m6_sectors.py")))


def _elements(stream, start, count, tag, nodes):
    kind, width = (5, 8) if tag == 4 else (3, 4)
    rows = np.loadtxt(stream, comments=None, dtype=np.int32, max_rows=count, ndmin=2)
    if (rows.shape != (count, width + 5) or not np.array_equal(rows[:, 0], np.arange(start, start+count))
            or not np.all(rows[:, 1:5] == [kind, 2, tag, tag])
            or rows[:, 5:].min() < 1 or rows[:, 5:].max() > nodes):
        raise ValueError("Unexpected element IDs, groups or node references.")
    return rows[:, 5:] - 1


def _keys(ids):
    return np.sort(ids.astype(np.int32), axis=1).view("V16").ravel()


def match_faces(surfaces, boundary, shared):
    ids, counts = np.unique(np.concatenate(surfaces), return_counts=True)
    if (counts.max() > 2 or (counts == 2).sum() != shared
            or not np.array_equal(ids[counts == 1], np.sort(_keys(boundary)))):
        raise ValueError("Unmatched internal or exterior faces.")


def wall_layers(nodes, wall, cells):
    """Trace ten uninterrupted rows in the export order and measure corner lengths."""
    layers = cells[:len(wall)*10].reshape(10, len(wall), 8)
    if (not np.array_equal(wall, layers[0][:, [0, 3, 2, 1]])
            or not np.array_equal(layers[:-1, :, 4:], layers[1:, :, :4])):
        raise ValueError("Broken ten-layer wall column.")
    lower = nodes[layers[:, :, :4]]
    upper = nodes[layers[:, :, 4:]]
    lengths = np.linalg.norm(upper - lower, axis=3)
    if (not np.isfinite(lengths).all() or np.any(lengths <= 0)
            or not np.allclose(np.linalg.norm(upper[-1] - lower[0], axis=2), lengths.sum(axis=0),
                               atol=1e-12, rtol=1e-10)):
        raise ValueError("Non-straight wall extrusion.")
    return lengths[0].mean(axis=1)*1000, lengths.sum(axis=0).mean(axis=1)*1000


def span_census(nodes, wall):
    """Count only represented faces. Never claim wing coverage from a CAD parameter."""
    from whisper.qualification.wing_case import FULL_SEMISPAN

    table = json.loads(CHECK["MANIFEST"].with_name("wall-function-spacing.json").read_bytes())
    y = nodes[wall, 1]
    centres = y.mean(axis=1)
    eta = abs(centres) / FULL_SEMISPAN
    bins = []
    for lo, hi in table["span_bins"]:
        keep = (eta >= lo) & ((eta < hi) | ((hi == 1) & (eta == hi)))
        bins.append(dict(span=[lo, hi], positive=int((keep & (centres > 0)).sum()),
                         negative=int((keep & (centres < 0)).sum())))
    if sum(b["positive"] + b["negative"] for b in bins) != len(wall):
        raise ValueError("Incomplete span inventory.")
    return dict(maximum_semispan_fraction=float(abs(y).max() / FULL_SEMISPAN),
                represented_columns=bins, complete_wing_census=False)


def write_wall(path, nodes, wall, lengths, paired):
    import pyvista as pv

    if path.suffix.lower() != ".vtp" or path.exists():
        raise ValueError("Choose a new VTP file for the wall.")
    ids, local = np.unique(wall.ravel(), return_inverse=True)
    faces = np.column_stack([np.full(len(wall), 4), local.reshape(-1, 4)])
    grid = pv.PolyData(nodes[ids], faces)
    first, depth = (np.concatenate(field) for field in zip(*lengths))
    grid.cell_data["First layer length (mm)"] = first
    grid.cell_data["Ten layer length (mm)"] = depth
    grid.set_active_scalars("First layer length (mm)", preference="cell")
    boundary = grid.extract_feature_edges(feature_edges=False, manifold_edges=False,
                                          non_manifold_edges=True, boundary_edges=True)
    span = len(wall) // 608
    root_nodes = int((grid.points[:, 1] == 0).sum())
    if (grid.n_points != (span + 1)*609 or boundary.n_cells != 2*(span + 608)
            or root_nodes != (609 if paired else 0)
            or len(np.unique(grid.connectivity().cell_data["RegionId"])) != 1):
        raise ValueError("Disconnected wall or unexpected edge census.")
    grid.save(path, binary=True)
    reopened = pv.read(path)
    if (not np.array_equal(grid.points, reopened.points) or not np.array_equal(grid.faces, reopened.faces)
            or any(not np.array_equal(grid.cell_data[key], reopened.cell_data[key]) for key in grid.cell_data)):
        raise ValueError("VTP round trip changed the wall.")
    return dict(wall_quads=grid.n_cells, wall_nodes=grid.n_points, root_nodes=root_nodes,
                open_perimeter_edges=boundary.n_cells,
                mean_corner_first_mm=[float(first.min()), float(first.max())],
                mean_corner_ten_mm=[float(depth.min()), float(depth.max())])


def audit(path, row, paired, wall_vtp=None):
    import pyvista as pv

    surfaces, totals, lengths = [], [], []
    jac = volume = math.inf
    root = 0
    with path.open("rb") as stream:
        header = [stream.readline().strip().decode("ascii") for _ in range(11)]
        if header != ["$MeshFormat", "2.2 0 8", "$EndMeshFormat", "$PhysicalNames", "4",
                      '2 1 "wing"', '2 2 "outer"', '2 3 "sides"', '3 4 "fluid"',
                      "$EndPhysicalNames", "$Nodes"] or int(stream.readline()) != row["nodes"]:
            raise ValueError("Unexpected MSH header.")
        nodes = np.empty((row["nodes"], 3))
        for start in range(0, len(nodes), 100000):
            take = min(len(nodes)-start, 100000)
            xyz = np.loadtxt(stream, comments=None, max_rows=take, ndmin=2)
            if (xyz.shape != (take, 4) or not np.isfinite(xyz).all()
                    or not np.array_equal(xyz[:, 0], np.arange(start+1, start+take+1))):
                raise ValueError("Invalid node table.")
            nodes[start:start+take] = xyz[:, 1:]
        counts = [row[k] for k in ("ten_row_columns", "outer_faces", "side_faces")]
        if (stream.readline().strip() != b"$EndNodes" or stream.readline().strip() != b"$Elements"
                or int(stream.readline()) != sum(counts) + row["hexes"]):
            raise ValueError("Incorrect mesh counts.")
        start, patches = 1, []
        for tag, count in enumerate(counts, 1):
            patches.append(_elements(stream, start, count, tag, len(nodes)))
            start += count
        boundary = np.concatenate(patches)
        if paired and (nodes[boundary, 1] == 0).all(axis=1).any():
            raise ValueError("Exposed root patch.")
        size, extra = divmod(row["hexes"], row["slabs"])
        width, remainder = divmod(counts[0], row["slabs"])
        if extra or remainder or paired and row["slabs"] % 2:
            raise ValueError("Unbalanced slab count.")
        used = np.zeros(len(nodes), dtype=bool)
        for block in range(row["slabs"]):
            cells = _elements(stream, start, size, 4, len(nodes))
            start += size
            lengths.append(wall_layers(nodes, patches[0][block*width:(block+1)*width], cells))
            ids, local = np.unique(cells.ravel(), return_inverse=True)
            used[ids] = True
            y = nodes[ids, 1]
            if paired and ((y < 0).any() if block < row["slabs"]//2 else (y > 0).any()):
                raise ValueError("Cell crossed the center plane.")
            grid = pv.UnstructuredGrid({pv.CellType.HEXAHEDRON: local.reshape(-1, 8)}, nodes[ids])
            signed = grid.compute_cell_sizes(length=False, area=False)["Volume"]
            scaled = grid.cell_quality("scaled_jacobian")["scaled_jacobian"]
            if (grid.n_cells != size or not np.isfinite(signed).all() or not np.isfinite(scaled).all()
                    or signed.min() <= 0 or scaled.min() <= 0):
                raise ValueError("Inverted or degenerate hex.")
            volume = min(volume, float(signed.min()))
            jac = min(jac, float(scaled.min()))
            totals.append(float(signed.sum()))
            surface = grid.extract_surface(algorithm="dataset_surface")
            faces = surface.faces.reshape(-1, 5)
            if (faces[:, 0] != 4).any():
                raise ValueError("Non-quad face.")
            quads = ids[surface["vtkOriginalPointIds"][faces[:, 1:]]]
            root += int((nodes[quads, 1] == 0).all(axis=1).sum())
            surfaces.append(_keys(quads))
        if stream.readline().strip() != b"$EndElements" or stream.read().strip() or not used.all():
            raise ValueError("Trailing elements or orphan nodes.")
    match_faces(surfaces, boundary, row["shared_slab_faces"])
    total = math.fsum(totals)
    if root != 2*row.get("root_shared_faces", 0) or not math.isclose(total, row["volume"], rel_tol=1e-6):
        raise ValueError(f"Root or volume mismatch {root} {total}")
    preview = {} if wall_vtp is None else write_wall(wall_vtp, nodes, patches[0], lengths, paired)
    return dict(**preview, **span_census(nodes, patches[0]), verified_ten_row_columns=sum(len(r[0]) for r in lengths),
                cells=row["hexes"], exterior_faces=len(boundary), shared_faces=row["shared_slab_faces"],
                paired_root_faces=root//2, min_scaled_jacobian=jac, min_volume=volume, volume=total,
                msh_sha256=row["export"]["sha256"], pyvista=pv.__version__, vtk=list(pv.vtk_version_info))


def run(folder, output, paired, wall_vtp=None):
    skin = "both_wings" if paired else "main_skin"
    (name, (row, _)), = CHECK["skin_case"](folder, skin).items()
    result = audit(folder / name, row, paired, wall_vtp)
    CHECK["skin_case"](folder, skin)
    result["controls_sha256"] = sha256(CHECK["manifest"](False, skin=skin).read_bytes()).hexdigest()
    with output.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(result, stream, allow_nan=False, indent=2)
        stream.write("\n")
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--both-wings", action="store_true")
    cli.add_argument("--wall-vtp", type=Path, help="Also export the actual wall faces and measured layer lengths")
    args = cli.parse_args()
    print(run(args.folder, args.output, args.both_wings, args.wall_vtp))
