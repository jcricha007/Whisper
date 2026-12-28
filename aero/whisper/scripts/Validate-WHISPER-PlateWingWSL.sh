#!/usr/bin/env bash
# Called explicitly by the Windows validator. Runs entirely in an owned WSL workspace.
set -euo pipefail
whisper_source=$1
whisper_output=$2
whisper_foam=$3
whisper_budget=$4
whisper_mode=${5:-solve}
whisper_shrinker=${6:-medial_axis}
whisper_level=${7:-4}
if [[ ! -f "$whisper_foam/etc/bashrc" ]]; then
    echo "OpenCFD v2606 is missing at $whisper_foam. Run the existing setup-slipstream-wsl.sh recipe first." >&2
    exit 2
fi
whisper_work=$(mktemp -d "$HOME/whisper-w027-XXXXXXXX")
printf '%s\n' "$whisper_work" > "$whisper_output/wsl-workspace.txt"
cp -a "$whisper_source" "$whisper_work/whisper"
python3 -m venv "$whisper_work/venv"
whisper_python="$whisper_work/venv/bin/python"
"$whisper_python" -m pip install "$whisper_work/whisper[test,cfd,qualification,viewer]" > "$whisper_output/wsl-install.log" 2>&1
export PYTHONPATH="$whisper_work/whisper/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
"$whisper_python" - "$whisper_work/plan.json" "$whisper_foam" "$whisper_budget" "$whisper_mode" "$whisper_shrinker" "$whisper_level" <<'PY'
import json,sys
from pathlib import Path
Path(sys.argv[1]).write_text(json.dumps({'runtime':{'root':sys.argv[2]},'mode':sys.argv[4],'layer_shrinker':sys.argv[5],'surface_level':int(sys.argv[6]),'iterations':int(sys.argv[3]),'stage_timeout_seconds':3600}))
PY
# Exit 0 means acquisition completed; scientific failures are retained in report.json.
"$whisper_python" -m whisper.cli qualification native-wing "$whisper_work/plan.json" --output "$whisper_work/wing" > "$whisper_output/wing-acquisition.json"
"$whisper_python" -m whisper.cli qualification inspect-native-wing "$whisper_work/wing" > "$whisper_output/wing-replay-linux.json"
# Copy the sealed evidence, not a lossy export. Original Linux logs remain in place.
cp -a "$whisper_work/wing" "$whisper_output/wing"
printf 'Linux native campaign retained at %s\n' "$whisper_work/wing"
