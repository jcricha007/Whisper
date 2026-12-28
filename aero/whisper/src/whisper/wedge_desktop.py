"""Display-independent client for the pinned native wedge workflow."""
from pathlib import Path

from .wedge import inspect_wedge, prepare_wedge, run_wedge


class WedgeSession:
    """Selections are paths only; every action rechecks retained evidence."""

    def __init__(self):
        self.package_path = None
        self.run_path = None

    def prepare(self, mesh, output):
        prepare_wedge(mesh, output)
        return self.open_package(output)

    def open_package(self, root):
        root = Path(root).absolute()
        result = inspect_wedge(root)
        if result['kind'] != 'supersonic-wedge-package':
            raise ValueError('Select a prepared wedge package, not a run.')
        self.package_path = root
        self.run_path = None
        return result

    def inspect_package(self):
        if self.package_path is None:
            raise ValueError('Prepare or open a wedge package first.')
        return inspect_wedge(self.package_path)

    def open_run(self, root):
        root = Path(root).absolute()
        result = inspect_wedge(root)
        if result['kind'] != 'supersonic-wedge-run':
            raise ValueError('Select a sealed wedge run, not a package.')
        self.run_path = root
        # A relocated run carries the exact package needed for an explicit rerun.
        self.package_path = root/'inputs'
        return result

    def inspect_run(self):
        if self.run_path is None:
            raise ValueError('Run or open a wedge result first.')
        return inspect_wedge(self.run_path)

    def run(self, executable, output, *, timeout_seconds=900, threads=2, cancel=None, mesh_format="CGNS"):
        self.inspect_package()
        output = Path(output).absolute()
        # An exception must not cause an old result to masquerade as this attempt.
        # Keep the previous selection on preflight failure; publish only sealed runs.
        try:
            run_wedge(self.package_path, executable, output,
                      timeout_seconds=timeout_seconds, threads=threads, cancel=cancel, mesh_format=mesh_format)
            return self.open_run(output)
        except (ValueError, OSError) as exc:
            raise ValueError(f'{exc}\nRequested output: {output}. '
                             'Any partial files are retained; retry in a fresh folder.') from exc
