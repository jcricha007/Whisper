#!/usr/bin/env bash
# Explicitly invoked by Test-WHISPER-WingFlow.ps1; never remesh or mutate the input.
set -euo pipefail
whisper_source=$1
whisper_output=$2
whisper_mesh=$3
whisper_iterations=$4
whisper_longer=$5
whisper_timeout=$6
whisper_mode=$7
[[ "$whisper_mesh" == /* && -d "$whisper_mesh" ]] || { echo 'Supply an absolute Linux mesh capture directory.' >&2; exit 2; }
[[ "$whisper_mode" == screened || "$whisper_mode" == diagnostic ]] || exit 2
whisper_work=$(mktemp -d "$HOME/whisper-w030-XXXXXXXX")
printf '%s\n' "$whisper_work" > "$whisper_output/wsl-runner-path.txt"
trap 'printf "Retained Linux runner: %s\n" "$whisper_work"' EXIT
cp -a "$whisper_source" "$whisper_work/whisper"
python3 -m venv "$whisper_work/venv"
whisper_python="$whisper_work/venv/bin/python"
"$whisper_python" -m pip install "$whisper_work/whisper[viewer]" > "$whisper_output/wsl-install.log" 2>&1
export PYTHONPATH="$whisper_work/whisper/src" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cd "$whisper_work/whisper"
"$whisper_python" -c 'import pathlib,sys,whisper; assert pathlib.Path(whisper.__file__).resolve()==pathlib.Path(sys.argv[1]).resolve()' "$whisper_work/whisper/src/whisper/__init__.py"
whisper_flags=()
if [[ "$whisper_mode" == diagnostic ]]; then whisper_flags+=(--diagnostic); fi
whisper_exit=0
for whisper_name in baseline longer; do
    whisper_budget=$whisper_iterations
    whisper_input=$whisper_mesh
    if [[ "$whisper_name" == longer ]]; then
        whisper_budget=$whisper_longer
        whisper_input="$whisper_work/baseline/source"
    fi
    set +e
    "$whisper_python" -m whisper.cli qualification run-wing-flow "$whisper_input" \
        --output "$whisper_work/$whisper_name" --iterations "$whisper_budget" \
        --timeout "$whisper_timeout" "${whisper_flags[@]}" \
        > "$whisper_output/$whisper_name.json" 2> >(tee "$whisper_output/$whisper_name-progress.log")
    whisper_exit=$?
    set -e
    if [[ -d "$whisper_work/$whisper_name" ]]; then
        cp -a "$whisper_work/$whisper_name" "$whisper_output/$whisper_name"
    fi
    if [[ "$whisper_exit" != 0 && "$whisper_exit" != 3 ]]; then exit "$whisper_exit"; fi
    "$whisper_python" -m whisper.cli qualification inspect-wing-flow "$whisper_output/$whisper_name" > "$whisper_output/replay-linux-$whisper_name.json"
    # A failed baseline remains reviewable. Do not automatically spend another budget.
    if [[ "$whisper_name" == baseline && "$whisper_exit" != 0 ]]; then exit "$whisper_exit"; fi
done
"$whisper_python" -m whisper.cli qualification compare-wing-flows "$whisper_work/baseline" "$whisper_work/longer" \
    --output "$whisper_output/comparison" > "$whisper_output/comparison.json"
"$whisper_python" -m whisper.cli qualification inspect-wing-flow-comparison "$whisper_output/comparison" > "$whisper_output/replay-linux-comparison.json"
exit "$whisper_exit"
