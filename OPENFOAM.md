# OpenCFD v2612 for VALINOR

RIPTIDE, WHISPER and VORTEX use profile `opencfd-v2612/1`. The default Linux root is `/opt/OpenFOAM/OpenFOAM-v2612` and the default WSL registration is `Ubuntu` (Ubuntu 24.04). Keep older installations and evidence separate. A result from v1912 or v2606 remains a result from that version.

## Prepare one installation

Use the [OpenCFD v2612 release](https://www.openfoam.com/news/main-news/openfoam-v2612) and obtain the original source tarball from the [release history](https://www.openfoam.com/download/release-history). Ubuntu packages were announced for January 2027. The source route uses system MPI and the distribution build dependencies. On a clean Ubuntu 24.04 workstation, provision a writable `/opt/OpenFOAM` directory for the build account. Leave an existing installation unchanged.

```bash
sudo apt-get update
sudo apt-get install build-essential flex bison cmake zlib1g-dev libboost-system-dev libboost-thread-dev libopenmpi-dev openmpi-bin libreadline-dev libncurses-dev libxt-dev libscotch-dev libptscotch-dev libfftw3-dev libcgal-dev python3 python3-venv python3-numpy
bash tools/build-openfoam-v2612.sh "$HOME/Downloads/OpenFOAM-v2612.tgz"
python3 aero/whisper/src/whisper/slipstream/foam_runtime.py
```

Build once, then run the probe from each checkout. Save the returned JSON with the study. The published MD5 is an artifact identifier. Obtain the archive through a trusted channel. The installer records SHA-256 locally. If using another distribution, configure WSL accordingly and keep the same OpenCFD release and root.

## Acceptance

The environment, library, command paths, banners and hashes are checked before solver work. A successful probe is an installation check. Repeat the native benchmark and preserve the mesh, settings, convergence and engineering comparisons under a new run ID before promoting a result.

Run `bash aero/whisper/scripts/setup-slipstream-wsl.sh "$PWD/aero/whisper" "$HOME/whisper-v2612"` inside Ubuntu, then select the v2612 root and Ubuntu in the launcher. The Slipstream probe additionally requires the compressible solvers, meshing tools, MPI and libraries. Repeat the M6 workflow before accepting a new baseline.
