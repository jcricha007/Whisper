#!/usr/bin/env bash
# Explicitly invoked by Test-WHISPER-WingStudy.ps1. Each invocation owns its runner.
set -euo pipefail
whisper_source=$1
whisper_output=$2
whisper_foam=$3
whisper_levels=$4
whisper_count=$5
whisper_existing=${6:--}
whisper_retry=${7:--}
[[ -f "$whisper_foam/etc/bashrc" ]] || { echo "OpenCFD missing: $whisper_foam" >&2; exit 2; }
whisper_work=$(mktemp -d "$HOME/whisper-w029-XXXXXXXX")
printf '%s\n' "$whisper_work" > "$whisper_output/wsl-runner-path.txt"
trap 'printf "Retained Linux runner: %s\n" "$whisper_work"' EXIT
cp -a "$whisper_source" "$whisper_work/whisper"
python3 -m venv "$whisper_work/venv"
whisper_python="$whisper_work/venv/bin/python"
"$whisper_python" -m pip install "$whisper_work/whisper[test,cfd,qualification,viewer]" > "$whisper_output/wsl-install.log" 2>&1
export PYTHONPATH="$whisper_work/whisper/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$whisper_work/whisper"
"$whisper_python" -c 'import pathlib,sys,whisper; assert pathlib.Path(whisper.__file__).resolve()==pathlib.Path(sys.argv[1]).resolve()' "$whisper_work/whisper/src/whisper/__init__.py"
if [[ "$whisper_existing" == '-' ]]; then
    whisper_study="$whisper_work/study"
    "$whisper_python" - "$whisper_work/plan.json" "$whisper_foam" "$whisper_levels" <<'PY'
import sys
from pathlib import Path
from whisper.qualification.wing_study import WingStudyPlan
plan = WingStudyPlan(runtime={'root':sys.argv[2]}, surface_levels=[int(v) for v in sys.argv[3].split(',')])
Path(sys.argv[1]).write_text(plan.model_dump_json(indent=2), encoding='utf-8')
PY
    "$whisper_python" -m whisper.cli qualification prepare-wing-study "$whisper_work/plan.json" --output "$whisper_study" > "$whisper_output/prepared.json"
else
    whisper_study=$whisper_existing
    [[ "$whisper_study" == /* && -d "$whisper_study" ]] || { echo 'Existing study must be an absolute Linux directory.' >&2; exit 2; }
    "$whisper_python" - "$whisper_study" "$whisper_foam" <<'PY'
import sys
from pathlib import Path
from whisper.qualification.capture import read_json
from whisper.qualification.wing_study import inspect_wing_study
inspect_wing_study(sys.argv[1])
assert read_json(Path(sys.argv[1])/'definition/plan.json')['runtime']['root'] == sys.argv[2], 'OpenFOAM root differs from frozen study'
PY
fi
printf '%s\n' "$whisper_study" > "$whisper_output/linux-study-path.txt"
if [[ "$whisper_retry" != '-' ]]; then
    "$whisper_python" -m whisper.cli qualification retry-wing-study-case "$whisper_study" "$whisper_retry" > "$whisper_output/retry.json"
fi
set +e
"$whisper_python" -m whisper.cli qualification advance-wing-study "$whisper_study" --max-cases "$whisper_count" > "$whisper_output/advance.json" 2> >(tee "$whisper_output/native-progress.log")
whisper_exit=$?
set -e
if [[ "$whisper_exit" != 0 && "$whisper_exit" != 3 ]]; then
    cat "$whisper_output/native-progress.log" >&2
    exit "$whisper_exit"
fi
# Even an incomplete acquisition exports all attempt logs and honest state.
"$whisper_python" -m whisper.cli qualification export-wing-study "$whisper_study" --output "$whisper_output/study-snapshot" > "$whisper_output/export.json"
"$whisper_python" -m whisper.cli qualification inspect-wing-study "$whisper_output/study-snapshot" > "$whisper_output/replay-linux.json"
printf 'Resume this working study: %s\n' "$whisper_study"
exit "$whisper_exit"
