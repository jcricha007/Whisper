"""Regenerate the spacing of existing SU2 wall columns into a new mesh."""
from array import array
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from whisper.mesh_jacobians import hex_jacobian_bound, prism_minimum
from .cfd_layer_coverage import WallGeometry, _area, _quad_area
from .cfd_layer_review import review_su2_mesh
from .cfd_layer_sizing import NODE, correction_factor
from .cfd_transfer import digest, inspect_3d_mesh


def preview(review, plan):
    """Return the proposed scale only when every selected face can be corrected."""
    coverage = review.get("coverage", {})
    solved = coverage.get("solved", {})
    if (not plan or plan.method != NODE or coverage.get("requested_layers") != plan.count
            or plan.count < 2 or not solved.get("samples_sha256")
            or coverage.get("plan", {}).get("target_y_plus") != plan.target):
        raise ValueError("Match the solved wall to a SU2 plan with at least two existing layers.")
    if any(row["requested_faces"] != row["faces"] for row in coverage["markers"].values()):
        raise ValueError("Repair missing or short columns and unsupported wall faces before resizing.")
    factor = correction_factor(plan, solved["minimum"], solved["peak"])
    if factor is None:
        raise ValueError("Peak y+ meets the target. No spacing reduction needed.")
    return factor


class _Columns:
    """A point shared by two faces must have one foot, level and successor."""
    def __init__(self, points, count):
        self.count = count
        self.foot = np.full(len(points), -1, dtype=np.int64)
        self.level = np.full(len(points), -1, dtype=np.int32)
        self.next = np.full(len(points), -1, dtype=np.int64)

    def visit(self, i, bottom, top):
        if i > self.count:
            return
        a, b = bottom.ravel(), top.ravel()
        if i == 1:
            if np.any(self.level[a] > 0):
                raise ValueError("A column reaches another selected wall.")
            self.level[a], self.foot[a] = 0, a
        if (np.any(self.level[a] != i-1) or np.any((self.level[b] >= 0) & (self.level[b] != i))
                or np.any((self.next[a] >= 0) & (self.next[a] != b))
                or np.any((self.foot[b] >= 0) & (self.foot[b] != self.foot[a]))):
            raise ValueError("Inconsistent layer depth or intersecting wall columns.")
        self.foot[b], self.level[b], self.next[a] = self.foot[a], i, b
        if not np.array_equal(self.next[a], b) or not np.array_equal(self.foot[b], self.foot[a]):
            raise ValueError("Branched or merged wall column.")

    def resize(self, points, factor):
        # Scale cumulative distances from the wall. The first step gets
        # the full correction and the last interface remains fixed.
        mask = (self.level > 0) & (self.level < self.count)
        index = np.flatnonzero(mask)
        if not len(index) or np.any(self.next[index] < 0):
            raise ValueError("Selected column ends before the fixed interface.")
        scale = factor ** ((self.count-self.level[index])/(self.count-1))
        xyz = points.copy()
        xyz[index] += (scale-1)[:, None]*(points[index]-points[self.foot[index]])
        return xyz, mask


class _Geometry(WallGeometry):
    def __init__(self, *args):
        super().__init__(*args)
        self.blocks = {10: array("I"), 12: self.hexes, 13: self.prisms, 14: array("I"),
                       5: array("I"), 9: array("I")}

    def element(self, kind, indices, marker):
        super().element(kind, indices, marker)
        if kind not in (12, 13):
            self.blocks[kind].extend(indices)

    def quality(self, old, new, mask, checkpoint):
        results = {}
        for kind, width in ((10, 4), (12, 8), (13, 6), (14, 5), (5, 3), (9, 4)):
            cells = np.frombuffer(self.blocks[kind], dtype=np.uint32).reshape(-1, width)
            count, minimum = 0, float("inf")
            for offset in range(0, len(cells), 32768):
                checkpoint()
                block = cells[offset:offset+32768]
                block = block[mask[block].any(axis=1)]
                if not len(block):
                    continue
                if kind == 14:
                    raise ValueError("A pyramid touches the correction. Regenerate in the external mesher.")
                if kind in (5, 9):
                    _check_boundary(old[block], new[block], kind)
                    continue
                count += len(block)
                for xyz in (old, new):
                    p = xyz[block]
                    if kind == 12:
                        lower = hex_jacobian_bound(p)
                    elif kind == 13:
                        lower = prism_minimum(p)
                    else:
                        lower = np.linalg.det(p[:, 1:]-p[:, :1])
                    if not np.all(np.isfinite(lower) & (lower > 0)):
                        raise ValueError("Cannot verify a positive Jacobian for every affected cell.")
                    minimum = min(minimum, float(lower.min()))
            if count:
                results[str(kind)] = dict(cells=count, minimum_bound=minimum)
        if not results:
            raise ValueError("No affected volume cells.")
        return results


def _check_boundary(old, new, kind):
    """Permit sliding only within planar, consistently oriented side patches."""
    measure = _area if kind == 5 else _quad_area
    _, normal = measure(old)
    _, changed = measure(new)
    scale = np.linalg.norm(old-old[:, :1], axis=2).max(axis=1)
    distance = np.einsum("ijk,ik->ij", new-old[:, :1], normal)
    if (np.any(np.abs(distance) > scale[:, None]*1e-9)
            or not np.allclose(normal, changed, rtol=0, atol=1e-8)):
        raise ValueError("A side boundary would change shape. Use the original CAD mesher.")


def _write(source, path, xyz, mask, checkpoint):
    # Copy all connectivity and markers verbatim, with no rewrite of the
    # fixed wall, outer interface or untouched points.
    headers = {"NDIME", "NELEM", "NPOIN", "NMARK", "MARKER_TAG", "MARKER_ELEMS"}
    with source.open(encoding="utf-8-sig", newline="") as inp, path.open("x", encoding="utf-8", newline="") as out:
        for i, line in enumerate(inp):
            if i % 4096 == 0:
                checkpoint()
            out.write(line)
            key, sep, value = line.partition("%")[0].partition("=")
            if not sep:
                continue
            key = key.strip()
            if key not in headers:
                raise ValueError("Correction requires a standard single-zone mesh without extra sections.")
            if key == "NPOIN":
                if value.split() != [str(len(xyz))]:
                    raise ValueError("Correction does not support partitioned point tables.")
                j = 0
                while j < len(xyz):
                    if j % 4096 == 0:
                        checkpoint()
                    row = next(inp, None)
                    if row is None:
                        raise ValueError("Truncated mesh point list.")
                    data, comment, rest = row.partition("%")
                    if data.strip():
                        if mask[j]:
                            fields = [format(v, ".17g") for v in xyz[j]] + data.split()[3:]
                            row = " ".join(fields) + (" %" + rest if comment else "\n")
                        j += 1
                    out.write(row)


def remesh(review, plan, table, target, *, checkpoint=lambda: None):
    """Recheck the reviewed inputs, stage a correction, then publish exclusively."""
    factor = preview(review, plan)
    source = Path(review["source"])
    target = Path(target).expanduser().absolute()
    if target.suffix.lower() != ".su2" or target.exists() or target.is_symlink():
        raise ValueError("Choose a new .su2 file. Existing files are preserved.")
    if any((parent/"receipt.json").exists() for parent in target.resolve().parents):
        raise ValueError("Choose a location outside the sealed evidence.")
    capture = review["coverage"]
    if digest(source) != review["source_sha256"]:
        raise ValueError("Source mesh changed. Review it again.")
    walls = list(capture["markers"])
    geo = _Geometry(walls, plan.count, capture["unit"], plan)
    top = inspect_3d_mesh(source, geometry=geo, checkpoint=checkpoint)
    original = np.frombuffer(geo.xyz, dtype=np.float64).reshape(-1, 3)
    columns = _Columns(original, plan.count)
    current, _ = geo.measure(top, table, checkpoint, visit=columns.visit)
    if current != capture or top != review["topology"]:
        raise ValueError("Wall samples, plan or geometry changed. Repeat the review.")
    xyz, mask = columns.resize(original, factor)
    quality = geo.quality(original, xyz, mask, checkpoint)
    del columns, original, geo
    with TemporaryDirectory(dir=target.parent, prefix=".whisper-spacing-") as folder:
        stage = Path(folder)/"mesh.su2"
        _write(source, stage, xyz, mask, checkpoint)
        result = review_su2_mesh(stage, walls=walls, plan=plan, unit=capture["unit"], checkpoint=checkpoint)
        if result["topology"] != top or result["cell_types"] != review["cell_types"]:
            raise ValueError("Rebuilt mesh inventory changed.")
        for name, after in result["coverage"]["markers"].items():
            before = capture["markers"][name]
            if (after["depth"] != before["depth"] or after["area_m2"] != before["area_m2"]
                    or any(not np.isclose(after["first_mm"][k], factor*value, rtol=1e-6, atol=0)
                           for k, value in before["first_mm"].items())
                    or any(not np.isclose(after["total_mm"][k], value, rtol=1e-8, atol=0)
                           for k, value in before["total_mm"].items())):
                raise ValueError("Could not reproduce the requested spacing and extent.")
        if digest(source) != review["source_sha256"] or digest(stage) != result["source_sha256"]:
            raise ValueError("Mesh changed during correction.")
        checkpoint()
        # Both paths are on the same volume. Never replace a concurrent export.
        if os.name == "nt":
            os.rename(stage, target)
        else:
            os.link(stage, target)
    result["source"] = str(target)
    result["correction"] = dict(parent_sha256=review["source_sha256"], wall=capture["solved"],
                                factor=factor, target_y_plus=plan.target, fixed_depth=plan.count,
                                moved_points=int(mask.sum()), affected_cells=quality,
                                expected_peak=factor*capture["solved"]["peak"])
    return result
