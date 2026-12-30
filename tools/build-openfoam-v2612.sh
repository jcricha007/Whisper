#!/usr/bin/env bash
# Build in an operator-owned directory. This script never replaces an installation.
set -euo pipefail
if (( $# != 1 )); then
  echo "Usage: bash tools/build-openfoam-v2612.sh /path/to/OpenFOAM-v2612.tgz" >&2
  exit 2
fi
archive=$(realpath "$1")
base=/opt/OpenFOAM
root=$base/OpenFOAM-v2612
[[ -d "$base" && -w "$base" && ! -e "$root" ]] || {
  echo "Use a writable $base with no existing v2612 installation." >&2
  exit 2
}
# Match the publisher's release identifier. Authenticate the source separately.
[[ $(md5sum < "$archive" | cut -d' ' -f1) == f65db3f943766dcad1387a153d524e2c ]] || {
  echo 'Expected the original OpenCFD v2612 release tarball.' >&2
  exit 3
}
for name in g++ make flex bison mpicc mpirun python3; do
  command -v "$name" >/dev/null || { echo "Missing build prerequisite $name" >&2; exit 4; }
done
jobs=${FOAM_BUILD_JOBS:-2}
[[ "$jobs" =~ ^[1-9][0-9]*$ ]] || exit 5
mkdir "$root"
tar -xzf "$archive" --strip-components=1 --no-same-owner -C "$root"
cd "$root"
set --
set +eu
source "$root/etc/bashrc" >/dev/null || exit 6
set -eu
[[ "$WM_PROJECT_DIR" -ef "$root" && "${WM_PROJECT_VERSION#v}" == 2612 ]] || exit 7
./Allwmake -j "$jobs" >log.valinor-build 2>&1 || { tail -n 30 log.valinor-build >&2; exit 8; }
sha256sum "$archive" >valinor-source.sha256
simpleFoam -help
