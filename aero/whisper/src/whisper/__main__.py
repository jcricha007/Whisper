"""Launch the standalone workbench or an isolated native meshing worker."""
import sys


def main():
    args = sys.argv[1:]
    if args in (["--help"], ["-h"]):
        print("Usage: python -m whisper [--help | --version]")
        print("Without options, open the desktop workbench.")
        print("For command-line tools, use python -m whisper.cli --help.")
        return 0
    if args == ["--version"]:
        from whisper import __version__

        print(__version__)
        return 0
    workers = {"--mesh2d-worker": "cfd_mesh_worker", "--mesh3d-worker": "cfd_mesh3d", "--mesh-viewer": "cfd_mesh_view"}
    if len(sys.argv) > 1 and sys.argv[1] in workers:
        import importlib
        module = importlib.import_module("whisper.workbench." + workers[sys.argv[1]])
        return module.main(sys.argv[2:])
    from whisper.workbench.cfd_ui import main as launch
    return launch()


if __name__ == "__main__":
    raise SystemExit(main())
