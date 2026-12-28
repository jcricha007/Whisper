"""Results navigation, shared actions, and case context for WHISPER."""
from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, ttk

from .cfd_results_ui import ResultTableFrame
from .cfd_form_ui import WrappingRow as _HeaderLine
from .cfd_run import parse_config
from .cfd_view import PARAVIEW_EXTENSIONS, ResultFile, classify_result
from .paraview_embedded_ui import ParaViewFrame


class ResultsWorkspace(ttk.Frame):
    def __init__(self, parent, host):
        super().__init__(parent, padding=6)
        self.host = host
        self.case = None
        self.added_paths = set()
        self.all_results = []
        self.solver = ""
        self.settings_window = None
        self.case_title = tk.StringVar(self, "Choose a case")
        self.context = tk.StringVar(self)
        self.notice = tk.StringVar(self)
        self.source = tk.StringVar(self, "No result selected")
        self.viewer_status = tk.StringVar(self)
        header = self.header = _HeaderLine(self)
        header.pack(fill="x")
        header.add(ttk.Label(header, textvariable=self.case_title, font=("TkDefaultFont", 12, "bold")))
        for label, command in (("Change case", host._choose_view_case_directory),
                               ("Refresh", self.refresh), ("Open folder", host._open_view_case_folder)):
            header.add(ttk.Button(header, text=label, command=command))
        more = self._menu(header, "More")
        more.add_command(label="Add result file...", command=self.add_result)
        more.add_command(label="Viewer settings...", command=self.viewer_settings)
        more.add_separator()
        more.add_command(label="Open in ParaView", command=host._launch_selected_paraview)
        more.add_command(label="Open in system default", command=host._open_selected_external)
        self.live_check = ttk.Checkbutton(header, text="Live tables (2 s)",
                                         command=lambda: host.view_table_frame._toggle_live())
        header.add(self.live_check, gap=16, align_right=True)
        header.add(ttk.Button(header, text="Check results", command=lambda: host.view_table_frame.open_readiness()))
        self.surface_menu = self._menu(header, "Surface analysis")
        self.surface_menu.add_command(label="Wall y+", command=self.wall_y_plus)
        self.surface_menu.add_command(label="Wall loads...", command=lambda: host.view_table_frame.open_wall_loads())
        self.export_menu = self._menu(header, "Export", postcommand=self._export_state)
        self.export_menu.add_command(label="Data CSV...", command=lambda: host.view_table_frame.export_data())
        self.export_menu.add_command(label="Statistics CSV...", command=lambda: host.view_table_frame.export_statistics())
        self.export_menu.add_command(label="Plot image...", command=lambda: host.view_table_frame.chart.save_image())
        self.export_menu.add_command(label="3D image...", command=lambda: host.view_embedded_frame.save_image())
        context = self.context_line = _HeaderLine(self)
        context.pack(fill="x", pady=(0, 3))
        self.files_button = context.add(ttk.Button(context, text="Hide files", command=self.toggle_files))
        context.add(ttk.Label(context, textvariable=self.source), gap=8)
        context.add(ttk.Label(context, textvariable=self.context), gap=18)
        context.add(ttk.Label(context, textvariable=self.notice), gap=18)
        self.header_traces = [(variable, variable.trace_add("write", line.reflow)) for variable, line in (
            (self.case_title, header), (self.source, context), (self.context, context), (self.notice, context))]

        self.panes = ttk.Panedwindow(self, orient="horizontal")
        self.panes.pack(fill="both", expand=True)
        self.files = ttk.Frame(self.panes, padding=(0, 0, 8, 0), width=250)
        self.files.columnconfigure(0, weight=1)
        self.files.rowconfigure(1, weight=1)
        self.panes.add(self.files, weight=0)
        result_filter = ttk.Combobox(self.files, textvariable=host.view_filter, state="readonly",
                                    values=("All supported results", "ParaView datasets", "Tables"), width=26)
        result_filter.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 5))
        result_filter.bind("<<ComboboxSelected>>", lambda _event: host._refresh_view_results())
        columns = ("kind", "size", "modified", "location")
        host.view_tree = ttk.Treeview(self.files, columns=columns, displaycolumns=(), show="tree", selectmode="browse")
        host.view_tree.column("#0", width=245, minwidth=140)
        host.view_tree.grid(row=1, column=0, sticky="nsew")
        scrollbar = ttk.Scrollbar(self.files, command=host.view_tree.yview)
        scrollbar.grid(row=1, column=1, sticky="ns")
        host.view_tree.configure(yscrollcommand=scrollbar.set)
        host.view_tree.bind("<<TreeviewSelect>>", host._update_view_selection)
        ttk.Label(self.files, textvariable=host.view_selection_details, wraplength=240, justify="left").grid(
            row=2, column=0, columnspan=2, sticky="ew", pady=8)
        host.view_result_tabs = ttk.Notebook(self.panes)
        self.panes.add(host.view_result_tabs, weight=1)
        host.view_table_frame = ResultTableFrame(host.view_result_tabs, integrated=True)
        host.view_table_frame.on_loaded = self.table_loaded
        host.view_embedded_frame = ParaViewFrame(host.view_result_tabs, host.view_paraview_executable.get)
        host.view_result_tabs.insert(1, host.view_embedded_frame, text="3D Fields")
        host.view_result_tabs.bind("<<NotebookTabChanged>>", host._view_result_tab_changed)
        self.live_check.configure(variable=host.view_table_frame.live)
        self.bind("<Destroy>", self._destroyed, add="+")

    def _destroyed(self, event):
        if event.widget is self:
            for variable, token in self.header_traces:
                variable.trace_remove("write", token)
            self.header_traces.clear()
            # Drop Tk variables on their owning thread before worker GC can
            # collect the host/workspace callback cycle.
            for name in ("case_title", "context", "notice", "source", "viewer_status", "host", "settings_window"):
                setattr(self, name, None)

    def clear_view(self, message, *, clear_case=False):
        self.host.view_table_frame.clear(message)
        self.host.view_embedded_frame.stop()
        self.host.view_embedded_frame.path = None
        self.source.set("No result selected")
        if clear_case:
            self.case = None
            self.all_results = []
            self.added_paths.clear()
            self.case_title.set("Choose a case")
            self.context.set("")
            self.notice.set(message)

    @staticmethod
    def _menu(parent, label, *, side="left", **kwargs):
        button = ttk.Menubutton(parent, text=label)
        menu = tk.Menu(button, tearoff=False, **kwargs)
        button.configure(menu=menu)
        if isinstance(parent, _HeaderLine):
            parent.add(button)
        else:
            button.pack(side=side, padx=3)
        return menu

    def toggle_files(self):
        if str(self.files) in self.panes.panes():
            self.panes.forget(self.files)
            self.files_button.configure(text="Show files")
        else:
            self.panes.insert(0, self.files, weight=0)
            self.files_button.configure(text="Hide files")

    def prepare_results(self, case, results):
        if self.case != case:
            self.case = case
            self.added_paths.clear()
            self.host.view_table_frame.clear()
            self.host.view_embedded_frame.stop()
            self.host.view_embedded_frame.path = None
            self.notice.set("")
        known = {result.path for result in results}
        for path in sorted(self.added_paths):
            if path not in known:
                try:
                    stat = path.stat()
                    results.append(ResultFile(path, classify_result(path), stat.st_size, datetime.fromtimestamp(stat.st_mtime)))
                except OSError:
                    continue
        self.case_title.set(case.parent.name if case.name == "native_case" else case.name)
        self.solver = ""
        # Read the selected case's configuration, never an unrelated Run form.
        try:
            config = case / "case.cfg"
            if config.stat().st_size < 1024 * 1024:
                self.solver = parse_config(config.read_text(encoding="utf-8-sig")).get("SOLVER", "")
        except (OSError, ValueError):
            pass
        execution = "not assessed"
        try:
            terminal = case.parent / "terminal.json" if case.name == "native_case" else case / "terminal.json"
            if terminal.stat().st_size < 65536:
                status = json.loads(terminal.read_text(encoding="utf-8")).get("status")
                if status in {"completed", "cancelled", "failed", "timed_out"}:
                    execution = status.replace("_", " ")
        except (OSError, ValueError, AttributeError):
            pass
        self.context.set(f"Execution: {execution}   |   Convergence: not assessed   |   Model: {self.solver or 'unknown'}   |   {len(results)} result files")
        inviscid = self.solver in {"EULER", "INC_EULER"}
        self.surface_menu.entryconfigure(0, state="disabled" if inviscid else "normal")
        self.notice.set("Wall y+ is unavailable for this Euler case." if inviscid else "")
        self.all_results = list(results)
        return results

    def selected_details(self, path):
        host = self.host
        item = host.view_tree.selection()[0]
        values = host.view_tree.item(item, "values")
        host.view_selection_details.set(f"{values[0]}\n{values[1]}  |  {values[2]}\n{path}")
        self.source.set(f"Source: {path.name}")

    def select_path(self, path):
        host = self.host
        item = next((item for item, candidate in host.view_result_paths.items() if candidate == path), None)
        if item is not None:
            if host.view_tree.selection() != (item,):
                host.view_tree.selection_set(item)
                host.view_tree.focus(item)
                host.view_tree.see(item)
            self.selected_details(path)

    def selection_changed(self):
        host = self.host
        try:
            path = host._selected_view_result()
        except ValueError:
            return
        self.selected_details(path)
        panel, tabs = host.view_table_frame, host.view_result_tabs
        if panel._loading and panel._retain_on_error and panel.table is not None and path == panel.table.path:
            # Rebuilding the file list queues selection events for the retained
            # source. They must not supersede an explicit wall-analysis request.
            return
        if path.suffix.lower() in PARAVIEW_EXTENSIONS:
            if panel.table is not None and panel.table.path == path and panel._wall_only and tabs.select() != str(host.view_embedded_frame):
                return
            tabs.select(host.view_embedded_frame)
            self.tab_changed()
        else:
            if tabs.select() == str(host.view_embedded_frame):
                tabs.select(panel)
            panel.load(path, wall_only=False)

    def tab_changed(self):
        host = self.host
        tabs, panel, embedded = host.view_result_tabs, host.view_table_frame, host.view_embedded_frame
        if not tabs.winfo_viewable():
            return
        self.live_check.configure(state="disabled" if tabs.select() == str(embedded) else "normal")
        if tabs.select() == str(embedded):
            selected = host.view_result_paths.get(host.view_tree.selection()[0]) if host.view_tree.selection() else None
            candidates = [p for p in host.view_result_paths.values() if p.suffix.lower() in PARAVIEW_EXTENSIONS and p.is_file()]
            if selected not in candidates:
                selected = embedded.path if embedded.path in candidates else next(
                    (p for p in candidates if classify_result(p) == "Surface dataset"), next(iter(candidates), None))
            if selected is None:
                embedded.message.set("No 3D dataset is listed. Change the file filter or choose a case containing ParaView output.")
                self.source.set("No 3D dataset selected")
                return
            self.select_path(selected)
            if embedded.path != selected:
                embedded.load(selected)
            elif embedded.renderer is None:
                embedded.render()
        elif panel._loading:
            return
        elif panel.table is not None:
            self.table_loaded(panel.table)
        else:
            path = next((p for p in host.view_result_paths.values() if p.suffix.lower() not in PARAVIEW_EXTENSIONS), None)
            if path is not None:
                self.select_path(path)
                panel.load(path, wall_only=False)
            else:
                self.source.set("No table selected")

    def table_loaded(self, table):
        if self.host.view_result_tabs.select() != str(self.host.view_embedded_frame):
            if table.path not in self.host.view_result_paths.values():
                # Explicit analysis can open a dataset hidden by the file filter.
                # Expose it only after loading succeeds, so selection stays truthful.
                result = next((r for r in self.all_results if r.path == table.path), None)
                if result is not None:
                    item = self.host.view_tree.insert("", "end", text=f"{result.kind}: {result.path.name}",
                        values=(result.kind, self.host._format_file_size(result.size_bytes),
                                result.modified.strftime("%Y-%m-%d %H:%M:%S"), str(result.path)))
                    self.host.view_result_paths[item] = table.path
                    self.select_path(table.path)
                    self.host.view_filter.set("All supported results")
                    self.host._refresh_view_results()
            self.select_path(table.path)
            self.source.set(f"Source: {table.path.name}")

    def wall_y_plus(self):
        host = self.host
        if self.solver in {"EULER", "INC_EULER"}:
            self.notice.set("Wall y+ is unavailable for this Euler case. The previous result is retained.")
            return
        table = host.view_table_frame.table
        candidates = [r.path for r in self.all_results]
        selected = host.view_result_paths.get(host.view_tree.selection()[0]) if host.view_tree.selection() else None
        surfaces = [p for p in candidates if host._is_wall_dataset(p)]
        path = table.path if table is not None and table.y_plus else (
            selected if selected in surfaces else next(iter(surfaces), None))
        if path is None:
            path = selected if selected and selected.suffix.lower() == ".vtu" else next(
                (p for p in candidates if p.suffix.lower() == ".vtu"), None)
        if path is None and selected and selected.suffix.lower() in {".csv", ".tsv"}:
            path = selected
        if path is None:
            self.notice.set("No wall output is listed. Add an ASCII surface VTK, a y+ table, or a VTU with its matching surface CSV.")
            return
        host.view_result_tabs.select(host.view_table_frame)
        host.view_table_frame.load(path, force=True, wall_only=True, retain_on_error=True)

    def refresh(self):
        host = self.host
        host._refresh_view_results()
        if host.view_result_tabs.select() == str(host.view_embedded_frame):
            if host.view_embedded_frame.path is not None:
                # Restart the owned reader so modified files are actually read,
                # while retaining the field, camera and display controls.
                host.view_embedded_frame.stop()
                host.view_embedded_frame.render()
        elif host.view_table_frame.path is not None:
            host.view_table_frame.reload()

    def add_result(self):
        selected = filedialog.askopenfilename(parent=self.winfo_toplevel(), title="Add result file",
            filetypes=(("CFD results", "*.csv *.tsv *.vtk *.vtu *.vtp *.pvtu *.pvd *.vtm"), ("All files", "*.*")))
        if selected:
            path = Path(selected).resolve()
            if not self.host.view_case_directory.get().strip():
                self.host.view_case_directory.set(str(path.parent))
                self.host._refresh_view_results()
            self.added_paths.add(path)
            self.host.view_filter.set("All supported results")
            self.host._refresh_view_results()
            self.select_path(path)

    def _export_state(self):
        host = self.host
        table = host.view_table_frame.table
        in_3d = host.view_result_tabs.select() == str(host.view_embedded_frame)
        for index in range(3):
            self.export_menu.entryconfigure(index, state="normal" if table is not None and not in_3d else "disabled")
        self.export_menu.entryconfigure(3, state="normal" if in_3d and host.view_embedded_frame.image_path else "disabled")

    def viewer_settings(self):
        if self.settings_window is not None and self.settings_window.winfo_exists():
            self.settings_window.lift()
            return
        window = self.settings_window = tk.Toplevel(self)
        window.title("Results viewer settings")
        window.transient(self.winfo_toplevel())
        window.columnconfigure(0, weight=1)
        ttk.Label(window, text="ParaView executable").grid(row=0, column=0, sticky="w", padx=12, pady=8)
        entry = ttk.Entry(window, textvariable=self.host.view_paraview_executable, width=85)
        entry.grid(row=1, column=0, sticky="ew", padx=12)
        def check():
            from .paraview_embedded import find_pvpython
            try:
                find_pvpython(self.host.view_paraview_executable.get())
                self.viewer_status.set("ParaView runtime found. Rendering starts when you open 3D Fields.")
            except (OSError, ValueError, RuntimeError) as exc:
                self.viewer_status.set(str(exc))
        def browse():
            self.host._choose_paraview_executable()
            check()
        ttk.Button(window, text="Browse...", command=browse).grid(row=1, column=1, padx=8)
        entry.bind("<FocusOut>", lambda _event: check())
        entry.bind("<Return>", lambda _event: check())
        ttk.Label(window, textvariable=self.viewer_status, wraplength=700).grid(row=2, column=0, columnspan=2, sticky="w", padx=12, pady=8)
        ttk.Button(window, text="Done", command=window.destroy).grid(row=3, column=1, padx=8, pady=8)
        check()
