"""Reopen existing 2D/3D SU2 meshes in an isolated Gmsh viewer."""
from __future__ import annotations

import argparse
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from tkinter import messagebox


# SU2 uses VTK cell codes; Gmsh's corresponding linear element codes differ.
ELEMENTS = {3: (1, 2, 1), 5: (2, 3, 2), 9: (3, 4, 2), 10: (4, 4, 3),
            12: (5, 8, 3), 13: (6, 6, 3), 14: (7, 5, 3)}


def convert_su2(source: Path, destination: Path):
    """Stream a serial ASCII SU2 mesh to MSH 2.2, preserving boundary names/cells."""
    dimension = nodes = cells = None
    seen, names = set(), []
    element_count = 0
    max_node = -1
    with source.open(encoding="utf-8-sig") as stream, tempfile.TemporaryFile(mode="w+", encoding="utf-8") as node_rows, tempfile.TemporaryFile(mode="w+", encoding="utf-8") as element_rows:
        def line():
            for raw in stream:
                value = raw.split("%", 1)[0].strip()
                if value:
                    return value
            raise ValueError("Truncated SU2 mesh.")
        def section(expected):
            parts = line().split("=", 1)
            if len(parts) != 2 or parts[0].strip() != expected:
                raise ValueError(f"Expected {expected} in the SU2 mesh.")
            return parts[1].strip()
        def elements(count, dim, group):
            nonlocal element_count, max_node
            if count <= 0:
                raise ValueError("Mesh sections must be nonempty.")
            for _ in range(count):
                row = line().split()
                info = ELEMENTS.get(int(row[0]))
                if info is None or info[2] != dim or len(row) not in {info[1] + 1, info[1] + 2}:
                    raise ValueError("Unsupported or incomplete mesh element.")
                indices = [int(value) for value in row[1:info[1] + 1]]
                if min(indices) < 0:
                    raise ValueError("Mesh node indices cannot be negative.")
                max_node = max(max_node, max(indices))
                element_count += 1
                connectivity = " ".join(str(index + 1) for index in indices)
                element_rows.write(f"{element_count} {info[0]} 2 {group} {group} {connectivity}\n")
        for raw in stream:
            value = raw.split("%", 1)[0].strip()
            if not value:
                continue
            parts = value.split("=", 1)
            if len(parts) != 2:
                raise ValueError("Unexpected data outside a mesh section.")
            key, item = (part.strip() for part in parts)
            if key in {"NZONE", "IZONE", "NPERIODIC"}:
                raise ValueError("The viewer supports serial, single-zone, nonperiodic ASCII SU2 meshes.")
            if key not in {"NDIME", "NELEM", "NPOIN", "NMARK"} or key in seen:
                raise ValueError(f"Unsupported or duplicate mesh section: {key}.")
            seen.add(key)
            if key == "NDIME":
                dimension = int(item)
                if dimension not in {2, 3}:
                    raise ValueError("Choose a 2D or 3D SU2 mesh.")
            elif dimension is None:
                raise ValueError("NDIME must precede mesh cells/points.")
            elif key == "NELEM":
                cells = int(item)
                elements(cells, dimension, 1)
            elif key == "NPOIN":
                counts = item.split()
                if len(counts) != 1:
                    raise ValueError("Choose a serial SU2 mesh with one point count.")
                nodes = int(counts[0])
                if nodes <= 0:
                    raise ValueError("Mesh must contain points.")
                for index in range(nodes):
                    row = line().split()
                    if len(row) not in {dimension, dimension + 1}:
                        raise ValueError("Incomplete mesh point coordinates.")
                    xyz = [float(coordinate) for coordinate in row[:dimension]]
                    if not all(math.isfinite(coordinate) for coordinate in xyz):
                        raise ValueError("Mesh coordinates must be finite.")
                    if len(row) > dimension and int(row[-1]) != index:
                        raise ValueError("Mesh point IDs must follow their serial row order.")
                    if dimension == 2:
                        xyz.append(0.0)
                    node_rows.write(f"{index + 1} " + " ".join(format(coordinate, ".17g") for coordinate in xyz) + "\n")
            elif key == "NMARK":
                count = int(item)
                if count <= 0:
                    raise ValueError("Mesh must contain boundary markers.")
                for _ in range(count):
                    name = section("MARKER_TAG")
                    if not name or name in names or '"' in name or "\\" in name:
                        raise ValueError("Mesh boundary names must be unique and contain no quotes or backslashes.")
                    names.append(name)
                    elements(int(section("MARKER_ELEMS")), dimension - 1, len(names) + 1)
        if seen != {"NDIME", "NELEM", "NPOIN", "NMARK"} or max_node >= nodes:
            raise ValueError("Mesh is incomplete or references a nonexistent point.")
        with destination.open("w", encoding="utf-8", newline="\n") as output:
            output.write("$MeshFormat\n2.2 0 8\n$EndMeshFormat\n$PhysicalNames\n")
            output.write(f"{len(names) + 1}\n{dimension} 1 \"fluid\"\n")
            for index, name in enumerate(names, 2):
                output.write(f'{dimension - 1} {index} "{name}"\n')
            output.write(f"$EndPhysicalNames\n$Nodes\n{nodes}\n")
            node_rows.seek(0)
            shutil.copyfileobj(node_rows, output)
            output.write(f"$EndNodes\n$Elements\n{element_count}\n")
            element_rows.seek(0)
            shutil.copyfileobj(element_rows, output)
            output.write("$EndElements\n")
    return {"dimension": dimension, "nodes": nodes, "cells": cells, "boundaries": names}


def viewer_command(path: Path, *, error_path: Path | None = None):
    if getattr(sys, "frozen", False):
        command = [sys.executable, "--mesh-viewer", str(path)]
    else:
        command = [sys.executable, "-u", "-B", "-m", "whisper.workbench.cfd_mesh_view", str(path)]
    if error_path is not None:
        command += ["--error-file", str(error_path)]
    return command


class MeshViewer:
    """Keep conversion and the native window off Tk's event loop."""
    def __init__(self, parent, status):
        self.parent, self.status = parent, status
        self.jobs = []
        self.timer = None
        parent.bind("<Destroy>", self.destroy, add="+")

    def open(self, path: Path):
        import importlib.util
        path = path.expanduser().resolve()
        if path.suffix.lower() != ".su2" or not path.is_file():
            raise ValueError("Choose an existing .su2 mesh to view.")
        if importlib.util.find_spec("gmsh") is None:
            raise ValueError("Gmsh is not available in this application's Python environment.")
        environment = os.environ.copy()
        if not getattr(sys, "frozen", False):
            environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1]) + os.pathsep + environment.get("PYTHONPATH", "")
        with tempfile.NamedTemporaryFile(prefix="whisper-view-error-", suffix=".txt", delete=False) as error_file:
            error_path = Path(error_file.name)
        with tempfile.TemporaryFile(mode="w+b") as log:
            # Duplicate our handle so it remains available for error reporting.
            owned_log = os.fdopen(os.dup(log.fileno()), "r+b")
            try:
                process = subprocess.Popen(viewer_command(path, error_path=error_path), stdout=log, stderr=subprocess.STDOUT,
                                           env=environment, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            except Exception:
                owned_log.close()
                error_path.unlink(missing_ok=True)
                raise
        self.jobs.append((process, owned_log, path, error_path))
        self.status.set(f"Opening mesh in Gmsh: {path}")
        if self.timer is None:
            self.timer = self.parent.after(200, self.poll)

    def poll(self):
        self.timer = None
        for process, log, path, error_path in self.jobs[:]:
            code = process.poll()
            if code is None:
                continue
            if code:
                log.seek(0, os.SEEK_END)
                log.seek(max(0, log.tell() - 4000))
                details = log.read().decode("utf-8", errors="replace")
                try:
                    details = error_path.read_text(encoding="utf-8") or details
                except OSError:
                    pass
                self.status.set(f"Unable to open mesh: {path}")
                messagebox.showerror("Unable to view mesh", details or f"Viewer exited with code {code}.", parent=self.parent)
            else:
                self.status.set(f"Mesh viewer closed: {path}")
            log.close()
            error_path.unlink(missing_ok=True)
            self.jobs.remove((process, log, path, error_path))
        if self.jobs:
            self.timer = self.parent.after(200, self.poll)

    def destroy(self, event):
        if event.widget is self.parent:
            if self.timer is not None:
                self.parent.after_cancel(self.timer)
                self.timer = None
            # Existing native viewer windows may remain open after leaving CFD.
            def cleanup(process, error_path):
                process.wait()
                error_path.unlink(missing_ok=True)
            for process, log, _, error_path in self.jobs:
                log.close()
                threading.Thread(target=cleanup, args=(process, error_path), daemon=True).start()
            self.jobs.clear()


def main(argv=None):
    parser = argparse.ArgumentParser(description="View an existing SU2 mesh")
    parser.add_argument("mesh", type=Path)
    parser.add_argument("--error-file", type=Path)
    args = parser.parse_args(argv)
    try:
        import gmsh
        with tempfile.TemporaryDirectory(prefix="whisper-mesh-view-") as directory:
            converted = Path(directory) / (args.mesh.stem + ".msh")
            convert_su2(args.mesh, converted)
            gmsh.initialize(interruptible=False)
            try:
                gmsh.open(str(converted))
                gmsh.model.setFileName(str(args.mesh.resolve()))
                gmsh.logger.write(f"Viewing source SU2 mesh: {args.mesh.resolve()}", "info")
                gmsh.option.setNumber("Mesh.SurfaceEdges", 1)
                gmsh.fltk.run()
            finally:
                gmsh.finalize()
        return 0
    except Exception as exc:
        # Windowed packaged apps may have no Python stdout/stderr streams.
        if args.error_file is not None:
            args.error_file.write_text(f"Unable to view mesh: {exc}", encoding="utf-8")
        if sys.stderr is not None:
            print(f"Unable to view mesh: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
