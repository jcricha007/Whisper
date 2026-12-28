"""Drive the installed Windows workbench. Only a generated sphere may be run."""
import argparse
from contextlib import ExitStack
from importlib.metadata import distribution
import json
from pathlib import Path
import sys
import time
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
import traceback
from unittest.mock import patch


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def descendants(parent):
    for widget in parent.winfo_children():
        yield widget
        yield from descendants(widget)


def one(parent, kind, label=None):
    found = [widget for widget in descendants(parent)
             if isinstance(widget, kind) and (label is None or widget.cget("text") == label)]
    require(len(found) == 1, f"Expected one {kind.__name__} {label}, found {len(found)}")
    return found[0]


def wait_for(root, condition, errors, message, timeout=300):
    end = time.monotonic()+timeout
    while not condition():
        root.update()
        require(not errors, str(errors))
        require(time.monotonic() < end, message)
        time.sleep(.04)


def exercise(root, args, errors):
    from whisper.workbench.cfd_run3d_ui import Run3dFrame
    from whisper.workbench.cfd_preflight_ui import PreflightWindow
    from whisper.workbench.results_readiness_ui import ResultsReadinessWindow
    from whisper.workbench.cfd_transfer import digest

    frame = one(root, Run3dFrame)
    host = frame.host
    host.notebook.select(host.run_tab)
    frame.output.set(str(args.output))
    frame.mesh.set(str(args.mesh))
    smoke = args.su2 is not None
    if smoke:
        case = json.loads((args.mesh.parent.parent/"case.json").read_bytes())
        require(case["physics_recipe"] == "integration-smoke-only" and
                case["geometry"]["sha256"] == digest(args.mesh), "Expected native_3d_smoke sphere")
    frame.walls.set("aircraft" if smoke else "WING")
    frame.farfield.set("farfield" if smoke else "FARFIELD")
    frame.symmetry.set("" if smoke else "SYMMETRY")
    host.run_execution_mode.set("serial")
    host.run_openmp_enabled.set(False)
    values = dict(SOLVER="RANS", KIND_TURB_MODEL="SA", MACH_NUMBER=".8395", AOA="3.06",
                  REF_LENGTH=".64607", REYNOLDS_LENGTH=".64607", REYNOLDS_NUMBER="11.72e6",
                  REF_AREA=".762169", REF_ORIGIN_MOMENT_X=".25", CONV_NUM_METHOD_FLOW="JST")
    if smoke:
        values.update(REF_AREA=".7853981633974483", REF_LENGTH="1", REYNOLDS_LENGTH="1",
                      REYNOLDS_NUMBER="1e6", MACH_NUMBER=".3", AOA="2", SIDESLIP_ANGLE="3",
                      REF_ORIGIN_MOMENT_X="0", ITER="15", CFL_NUMBER="1", CONV_NUM_METHOD_FLOW="ROE")
        host.run_su2_executable.set(str(args.su2))
    for key, value in values.items():
        frame.inputs[key].set(value)
    root.update()
    print("Reviewing configuration", flush=True)
    one(frame, ttk.Button, "Review configuration").invoke()
    require(frame.prepared and not errors, str(errors or frame.message.get()))
    config, audit = frame.prepared
    plan = audit["memory_plan"]
    description = frame.console.get("1.0", "end")
    require("Estimated SU2 peak" in description and "Dividing spacing" in description and
            "Available now" in description, "Missing memory or refinement guidance")
    require(("No prism" in description) == smoke, "Unexpected RANS layer warning")
    if smoke:
        require("Extrapolation" in description, "Missing small-mesh warning")
    print("Checking visual preflight", flush=True)
    one(frame, ttk.Button, "Visual preflight").invoke()
    preflight = one(frame, PreflightWindow)
    wait_for(root, lambda: preflight.timer is None, errors, "Preflight timed out")
    require(hasattr(preflight, "report"), preflight.status.get())
    report = preflight.report
    require(report["memory_plan"] == plan and report["config"] == config and
            report["mesh_sha256"] == audit["mesh"]["sha256"], "Preflight and review disagree")
    require("Estimated SU2 peak" in preflight.details.get("1.0", "end") and
            len(preflight.canvas.find_all()) > 6, "Missing preflight guidance or geometry")
    preflight.destroy()
    print("Saving case", flush=True)
    frame.case_menu.invoke("Save new case")
    require(frame.config_path is not None, str(errors or frame.message.get()))
    saved = frame.config_path.parent
    manifest = json.loads((saved/"case.json").read_bytes())
    require(manifest["memory_plan"] == plan and digest(saved/"mesh.su2") == report["mesh_sha256"]
            and digest(frame.config_path) == manifest["config_sha256"], "Saved case differs")
    # A stale form must never change the selected saved input.
    frame.inputs["SOLVER"].set("EULER")
    if smoke:
        one(frame, ttk.Button, "Review configuration").invoke()
        require("No memory estimate" in frame.console.get("1.0", "end"),
                "Euler incorrectly inherited the SA estimate")
    confirmations = []
    def confirm(title, text, **kwargs):
        confirmations.append((title, text))
        return smoke and title == "Confirm saved mesh frame" and "Estimated SU2 peak" in text

    native = args.output/"native"
    print("Checking saved case launch", flush=True)
    with patch.object(messagebox, "askyesno", confirm), patch.object(simpledialog, "askinteger", return_value=180), \
            patch.object(filedialog, "asksaveasfilename", return_value=str(native)):
        frame.case_menu.invoke("Run saved case")
    require(len(confirmations) == 1 and "Estimated SU2 peak" in confirmations[0][1] and
            "Available now" in confirmations[0][1], str(errors or confirmations))
    if smoke:
        task = frame.process
        require(task is not None, str(errors or frame.message.get()))
        wait_for(root, lambda: frame.process is None, errors, "Native execution timed out")
        require(not task.error and task.result["execution"] == "completed", str(task.error or frame.message.get()))
        history = native/"native_case/history.csv"
    else:
        require(frame.process is None and not native.exists(), "Unexpected second solver launch")
        history = args.history

    print("Opening results and exporting the readiness review", flush=True)
    host.notebook.select(host.view_tab)
    table = host.view_table_frame
    table.load(history, force=True)
    wait_for(root, lambda: not table._loading, errors, "History load timed out")
    require(table.table is not None and table.table.path.resolve() == history.resolve(), table.message.get())
    one(host.view_tab, ttk.Button, "Check results").invoke()
    window = one(root, ResultsReadinessWindow)
    if smoke:
        window.attempt_button.invoke()
        wait_for(root, lambda: window.attempt_poll_id is None, errors, "Run verification timed out")
        require("attempt" in window.report, window.attempt_status.get())
    index = next(str(i) for i, row in enumerate(window.report["checks"]) if row["key"] == "forces")
    window.tree.selection_set(index)
    root.update()
    detail = window.action.get()
    if not smoke:
        require("drag counts" in detail and "CMy" in detail and "largest range" in detail, detail)
    output = args.output/"readiness.json"
    with patch.object(filedialog, "asksaveasfilename", return_value=str(output)):
        window.export_button.invoke()
    exported = json.loads(output.read_bytes())
    require(exported == window.report and exported["status"] == "incomplete", "Invalid exported review")
    if smoke:
        require(len(table.table.rows) == 15 and exported["attempt"]["history_sha256"] == digest(history),
                "Unexpected native history")
        require(exported["attempt"]["original_config_sha256"] == manifest["config_sha256"]
                and exported["attempt"]["mesh_sha256"] == manifest["mesh"]["sha256"],
                "Receipt must match the saved case")
    else:
        require("tail_range_counts" in exported["metrics"]["forces"]["CD"] and
                "mean_change" in exported["metrics"]["forces"]["CMy"], "Missing coefficient metrics")
    rows = len(table.table.rows)
    window.destroy()
    # Equal window means can conceal a pitching oscillation. Load a separate
    # diagnostic table without modifying or attaching it to the real run.
    fixture = args.output/"oscillation.csv"
    fixture.write_text("Inner_Iter,CL,CD,CMy\n" + "".join(
        f"{i},0.3,0.02,{.10 if i % 2 else .11}\n" for i in range(200)), encoding="ascii")
    table.load(fixture, force=True)
    wait_for(root, lambda: not table._loading, errors, "Oscillation table load timed out")
    one(host.view_tab, ttk.Button, "Check results").invoke()
    monitor = one(root, ResultsReadinessWindow)
    row = next(c for c in monitor.report["checks"] if c["key"] == "forces")
    require(row["status"] == "needs review" and "largest range CMy" in row["detail"] and
            monitor.report["metrics"]["forces"]["CMy"]["relative_mean_change"] == 0 and
            "attempt" not in monitor.report, "Pitch oscillation hidden by stable means or stale attempt")
    monitor.destroy()
    return dict(title=root.title(), tk=root.tk.call("info", "patchlevel"), mesh_sha256=report["mesh_sha256"],
                cells=report["cells"], nodes=report["nodes"], memory_plan=plan, layer_warning=smoke,
                review_preflight_save_match=True, saved_rans_confirmed_after_form_edit=True,
                native_launch=smoke, history_sha256=digest(history), rows=rows,
                equal_mean_pitch_oscillation_detected=True,
                results=exported["metrics"].get("forces", {}), status=exported["status"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--history", type=Path)
    mode.add_argument("--su2", type=Path, help="Run the generated sphere only")
    args = parser.parse_args()
    require(sys.platform == "win32" and sys.flags.isolated and sys.prefix != sys.base_prefix,
            "Run with the installed Windows environment's python -I")
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=False)
    dist = distribution("whisper-cfd")
    launcher, = [e for e in dist.entry_points if e.name == "whisper-gui"]
    launch = launcher.load()
    errors, result = [], {}
    loop = tk.Tk.mainloop

    def drive(root):
        try:
            result.update(exercise(root, args, errors))
        except Exception:
            errors.append(traceback.format_exc())
        finally:
            root.quit()

    def start(root, *params):
        root.attributes("-alpha", 0)
        root.report_callback_exception = lambda *exc: errors.append("".join(traceback.format_exception(*exc)))
        root.after(100, drive, root)
        loop(root, *params)
        root.destroy()

    with ExitStack() as stack:
        stack.enter_context(patch.object(tk.Tk, "mainloop", start))
        stack.enter_context(patch.object(sys, "argv", ["whisper-gui"]))
        for name in ("showerror", "showwarning"):
            stack.enter_context(patch.object(messagebox, name, lambda title, message, **kw: errors.append(str(message))))
        code = launch()
    require(code == 0 and not errors and result, "\n".join(errors) or "Workbench failed")
    site = Path(sys.prefix).resolve()/"Lib/site-packages"
    modules = [Path(module.__file__).resolve() for name, module in sys.modules.items()
               if (name == "whisper" or name.startswith("whisper.")) and getattr(module, "__file__", None)]
    require(modules and all(path.is_relative_to(site) for path in modules), "Non-installed WHISPER import")
    result.update(version=dist.version, installed_modules=len(modules), entry_point=launcher.value)
    (args.output/"desktop.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print("Installed desktop checks passed", flush=True)


if __name__ == "__main__":
    main()
