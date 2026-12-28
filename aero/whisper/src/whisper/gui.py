"""Standalone desktop interface for the Whisper execution pipeline."""

from __future__ import annotations

import os
import queue
import shutil
import threading
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
from tkinter.scrolledtext import ScrolledText

from pydantic import ValidationError

from whisper.service import run_native_case
from whisper.demo import install_su2_demo
from whisper.models import ConvergenceCriteria, ResultPackage
from whisper.su2_results import write_su2_result
from whisper.validation import load_case


def resolve_su2_executable(requested: str = "") -> str | None:
    """Resolve an explicit executable, Whisper override, PATH, or SU2_RUN."""
    candidate = requested.strip().strip('"')
    if candidate:
        path = Path(candidate).expanduser()
        if path.is_file():
            return str(path.resolve())
        discovered = shutil.which(candidate)
        if discovered:
            return discovered
        return None
    override = os.environ.get("WHISPER_SU2_COMMAND", "").strip()
    if override:
        resolved = resolve_su2_executable(override)
        if resolved:
            return resolved
    discovered = shutil.which("SU2_CFD") or shutil.which("SU2_CFD.exe")
    if discovered:
        return discovered
    su2_run = os.environ.get("SU2_RUN", "").strip().strip('"')
    if su2_run:
        for name in ("SU2_CFD.exe", "SU2_CFD"):
            path = Path(su2_run) / name
            if path.is_file():
                return str(path.resolve())
    return None


def relative_config(native_case: str | Path, config: str | Path) -> str:
    """Return a config path contained by the selected native case."""
    root = Path(native_case).resolve()
    path = Path(config).resolve()
    try:
        return path.relative_to(root).as_posix()
    except ValueError as exc:
        raise ValueError("The SU2 config must be inside the native case folder.") from exc


def run_and_assess(*, case_path: str | Path, native_case: str | Path,
    config: str | Path, output_directory: str | Path, timeout_seconds: float,
    executable: str, criteria: ConvergenceCriteria | None = None,
    cancel: threading.Event | None = None) -> ResultPackage:
    """Execute the same authoritative pipeline exposed by the Whisper CLI."""
    config_path = relative_config(native_case, config)
    outcome = run_native_case(case_path=case_path, native_case=native_case, config=config_path,
        output_directory=output_directory, timeout_seconds=timeout_seconds,
        executable=executable, criteria=criteria, cancel=cancel)
    return outcome.result


class WhisperGUI:
    """Small desktop client for case validation, SU2 execution, and assessment."""

    def __init__(self, root: tk.Tk, *, hosted: bool = False) -> None:
        self._hosted = hosted
        self.root = root
        self.root.title("Whisper CFD")
        self.root.geometry("1040x760")
        self.events: queue.Queue[tuple[str, object]] = queue.Queue()
        self.running = False
        self.cancel = threading.Event()
        self._closed = False
        self._poll_timer = None
        self.root.bind("<Destroy>", self._on_destroy, add="+")

        self.case_path = tk.StringVar()
        self.native_case = tk.StringVar()
        self.config_path = tk.StringVar()
        self.output_path = tk.StringVar()
        self.executable = tk.StringVar(value=resolve_su2_executable() or "")
        self.timeout = tk.StringVar(value="3600")
        self.status = tk.StringVar(value="Ready")
        self.current_result: ResultPackage | None = None

        self._build()
        from .branding import apply_tk_brand
        apply_tk_brand(self.root)
        self._poll_timer = self.root.after(100, self._poll_events)

    def _build(self) -> None:
        if not self._hosted:
            from .branding import brand_header
            brand_header(self.root, "Native SU2 execution and assessment")
        shell = ttk.Frame(self.root, padding=14)
        shell.pack(fill="both", expand=True)
        ttk.Label(shell, text="Whisper CFD", font=("Segoe UI", 18, "bold")).pack(anchor="w")
        ttk.Label(shell, text=("Standalone SU2 execution, provenance, and preliminary "
            "convergence assessment. Passing gates is not aerodynamic validation."),
            wraplength=950).pack(anchor="w", pady=(2, 12))

        inputs = ttk.LabelFrame(shell, text="Run definition", padding=10)
        inputs.pack(fill="x")
        rows = (
            ("Whisper case JSON", self.case_path, self._choose_case),
            ("Native SU2 case folder", self.native_case, self._choose_native),
            ("SU2 configuration", self.config_path, self._choose_config),
            ("New run output folder", self.output_path, self._choose_output),
            ("SU2_CFD executable", self.executable, self._choose_executable),
        )
        for row, (label, variable, command) in enumerate(rows):
            ttk.Label(inputs, text=label).grid(row=row, column=0, sticky="w", pady=3)
            ttk.Entry(inputs, textvariable=variable).grid(row=row, column=1,
                sticky="ew", padx=8, pady=3)
            ttk.Button(inputs, text="Browse…", command=command).grid(row=row,
                column=2, pady=3)
        ttk.Label(inputs, text="Timeout (seconds)").grid(row=5, column=0, sticky="w", pady=3)
        ttk.Entry(inputs, textvariable=self.timeout, width=14).grid(row=5, column=1,
            sticky="w", padx=8, pady=3)
        inputs.columnconfigure(1, weight=1)

        actions = ttk.Frame(shell)
        actions.pack(fill="x", pady=10)
        ttk.Button(actions, text="Check SU2", command=self._check_su2).pack(side="left")
        ttk.Button(actions, text="Install Demo…", command=self._install_demo).pack(
            side="left", padx=(6, 0))
        ttk.Button(actions, text="Validate Case", command=self._validate_case).pack(
            side="left", padx=6)
        self.run_button = ttk.Button(actions, text="Run + Assess", command=self._start_run)
        self.run_button.pack(side="left")
        ttk.Button(actions, text="Cancel run", command=self.cancel.set).pack(side="left", padx=6)
        ttk.Button(actions, text="Assess Existing Run…",
            command=self._assess_existing).pack(side="left", padx=6)

        results = ttk.LabelFrame(shell, text="Result quality gates", padding=8)
        results.pack(fill="both", expand=True)
        self.gates = ttk.Treeview(results,
            columns=("state", "measured", "criterion"), show="tree headings", height=10)
        self.gates.heading("#0", text="Gate")
        self.gates.heading("state", text="State")
        self.gates.heading("measured", text="Measured")
        self.gates.heading("criterion", text="Criterion")
        self.gates.column("#0", width=190)
        self.gates.column("state", width=70, anchor="center")
        self.gates.column("measured", width=180)
        self.gates.column("criterion", width=430)
        self.gates.pack(fill="both", expand=True)

        evidence = ttk.LabelFrame(shell, text="Aerodynamic evidence", padding=8)
        evidence.pack(fill="x", pady=(10, 0))
        self.evidence = ttk.Treeview(evidence, columns=("state", "detail"), show="tree headings", height=4)
        self.evidence.heading("#0", text="Claim")
        self.evidence.heading("state", text="State")
        self.evidence.heading("detail", text="Evidence / limitation")
        self.evidence.column("#0", width=180); self.evidence.column("state", width=100)
        self.evidence.column("detail", width=650)
        self.evidence.pack(fill="x")
        self._refresh_evidence()

        self.console = ScrolledText(shell, height=8, wrap="word", state="disabled",
            font=("Consolas", 9))
        self.console.pack(fill="both", pady=(10, 0))
        ttk.Label(shell, textvariable=self.status).pack(anchor="w", pady=(5, 0))

    def _choose_case(self) -> None:
        value = filedialog.askopenfilename(title="Choose Whisper case",
            filetypes=(("JSON", "*.json"), ("All files", "*.*")))
        if value:
            self.case_path.set(value)

    def _choose_native(self) -> None:
        value = filedialog.askdirectory(title="Choose native SU2 case folder")
        if value:
            self.native_case.set(value)

    def _choose_config(self) -> None:
        value = filedialog.askopenfilename(title="Choose SU2 configuration",
            initialdir=self.native_case.get() or None,
            filetypes=(("SU2 configuration", "*.cfg"), ("All files", "*.*")))
        if value:
            self.config_path.set(value)

    def _choose_output(self) -> None:
        value = filedialog.askdirectory(title="Choose parent folder for the new run")
        if value:
            self.output_path.set(str(Path(value) / "whisper-run"))

    def _choose_executable(self) -> None:
        value = filedialog.askopenfilename(title="Choose SU2_CFD executable",
            filetypes=(("Executable", "*.exe"), ("All files", "*.*")))
        if value:
            self.executable.set(value)

    def _log(self, message: str) -> None:
        self.console.configure(state="normal")
        self.console.insert("end", message.rstrip() + "\n")
        self.console.see("end")
        self.console.configure(state="disabled")

    def _check_su2(self) -> None:
        resolved = resolve_su2_executable(self.executable.get())
        if resolved:
            self.executable.set(resolved)
            self.status.set("SU2_CFD found")
            self._log(f"SU2_CFD: {resolved}")
        else:
            self.status.set("SU2_CFD not found")
            messagebox.showwarning("SU2 not found",
                "Install SU2 or browse to SU2_CFD.exe.", parent=self.root)

    def _validate_case(self) -> None:
        try:
            case = load_case(self.case_path.get())
        except (OSError, ValidationError, ValueError) as exc:
            messagebox.showerror("Invalid case", str(exc), parent=self.root)
            return
        self.status.set(f"Valid case: {case.case_id}")
        self._log(f"VALID: {case.case_id} (Tier {int(case.fidelity)}, {case.backend})")

    def _install_demo(self) -> None:
        parent = filedialog.askdirectory(title="Choose folder for the Whisper demo")
        if not parent:
            return
        destination = Path(parent) / "whisper-su2-naca0012"
        self.status.set("Downloading and verifying official SU2 demo…")
        self.root.update_idletasks()
        try:
            installed = install_su2_demo(destination)
        except (OSError, ValueError) as exc:
            self.status.set("Demo installation failed")
            messagebox.showerror("Demo installation failed", str(exc), parent=self.root)
            return
        self.case_path.set(str(installed.case_path))
        self.native_case.set(str(installed.native_case))
        self.config_path.set(str(installed.config_path))
        self.output_path.set(str(installed.suggested_output))
        self.status.set("Official SU2 demo installed and ready")
        self._log(f"DEMO: {installed.root}")
        self._log("Verified official SU2 v8.5.0 config and mesh Git identities.")

    def _values(self) -> dict[str, object]:
        executable = resolve_su2_executable(self.executable.get())
        if not executable:
            raise ValueError("Choose a valid SU2_CFD executable.")
        timeout = float(self.timeout.get())
        if timeout <= 0:
            raise ValueError("Timeout must be greater than zero.")
        for label, value in (("case JSON", self.case_path.get()),
            ("native case folder", self.native_case.get()),
            ("SU2 config", self.config_path.get()), ("output folder", self.output_path.get())):
            if not value.strip():
                raise ValueError(f"Choose the {label}.")
        return {"case_path": self.case_path.get(), "native_case": self.native_case.get(),
            "config": self.config_path.get(), "output_directory": self.output_path.get(),
            "timeout_seconds": timeout, "executable": executable}

    def _start_run(self) -> None:
        if self.running:
            return
        try:
            values = self._values()
        except (OSError, ValueError) as exc:
            messagebox.showerror("Cannot start", str(exc), parent=self.root)
            return
        self.running = True
        self.cancel.clear()
        self.current_result = None
        self._refresh_evidence()
        values["cancel"] = self.cancel
        self.run_button.configure(state="disabled")
        self.status.set("Running SU2…")
        self._log("Starting controlled Whisper run. Output is never overwritten.")
        threading.Thread(target=self._run_worker, args=(values,), daemon=False).start()

    def _on_destroy(self, event) -> None:
        if event.widget is self.root:
            self._closed = True
            self.cancel.set()
            if self._poll_timer is not None:
                self.root.after_cancel(self._poll_timer)
                self._poll_timer = None

    def _run_worker(self, values: dict[str, object]) -> None:
        try:
            result = run_and_assess(**values)
        except (OSError, ValidationError, ValueError) as exc:
            self.events.put(("error", str(exc)))
        except Exception as exc:  # keep a background failure visible to the user
            self.events.put(("error", f"Unexpected failure: {exc}"))
        else:
            self.events.put(("result", result))
        finally:
            self.events.put(("finished", None))

    def _assess_existing(self) -> None:
        selected = filedialog.askdirectory(title="Choose Whisper run folder")
        if not selected:
            return
        try:
            result = write_su2_result(selected, Path(selected) / "result.json")
        except (OSError, ValidationError, ValueError) as exc:
            messagebox.showerror("Assessment failed", str(exc), parent=self.root)
            return
        self.output_path.set(selected)
        self._show_result(result)

    def _show_result(self, result: ResultPackage) -> None:
        self.current_result = result
        for item in self.gates.get_children():
            self.gates.delete(item)
        for gate in result.quality_gates:
            self.gates.insert("", "end", text=gate.name,
                values=("PASS" if gate.passed else "FAIL", gate.measured, gate.criterion))
        self.status.set(f"Result: {result.status.value}")
        self._log(f"RESULT: {result.run_id} — {result.status.value}")
        self._log(f"CL={result.coefficients.lift}  CD={result.coefficients.drag}  "
            f"CM={result.coefficients.pitching_moment}")
        self._refresh_evidence()

    def _refresh_evidence(self) -> None:
        from .engineering_evidence import summarize
        self.evidence.delete(*self.evidence.get_children())
        for claim, state, detail in summarize(self.current_result):
            self.evidence.insert("", "end", text=claim, values=(state, detail))

    def _poll_events(self) -> None:
        self._poll_timer = None
        while not self._closed:
            try:
                kind, payload = self.events.get_nowait()
            except queue.Empty:
                break
            if kind == "result":
                self._show_result(payload)  # type: ignore[arg-type]
            elif kind == "error":
                self.status.set("Run failed")
                self._log(str(payload))
                messagebox.showerror("Whisper run failed", str(payload), parent=self.root)
            elif kind == "finished":
                self.running = False
                self.run_button.configure(state="normal")
        if not self._closed:
            self._poll_timer = self.root.after(100, self._poll_events)


def main() -> int:
    root = tk.Tk()
    WhisperGUI(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

