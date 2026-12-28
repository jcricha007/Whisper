"""Live wall y+ reuses the results viewer and its background file reader."""

import time
import tkinter as tk
from tkinter import ttk

from .cfd_results_ui import ResultTableFrame
from .cfd_wall_live import WallSnapshotWatcher


class LiveWallYPlusFrame(ResultTableFrame):
    def __init__(self, parent):
        super().__init__(parent)
        self.load_button.pack_forget()
        self.live_check.pack_forget()
        self.reload_button.configure(text="Refresh wall snapshot", command=lambda: self.refresh_snapshot(final=True))
        self.watcher = None
        self.requested = None
        self._final_pending = False
        self.last_scan = 0
        self.snapshot_note = tk.StringVar(master=self)
        ttk.Label(self, textvariable=self.snapshot_note, wraplength=1050).pack(
            side="top", fill="x", pady=4, before=self.winfo_children()[0])
        self.clear_run()

    def clear(self, message="Waiting for saved wall output."):
        super().clear(message)
        self.metric_text.set("Wall y+ minimum, maximum, mean and P95 appear after the first saved snapshot.")
        self.chart.draw(lambda ax: ax.text(.5, .5, "Wall y+ requires a saved viscous flow solution", ha="center", va="center", transform=ax.transAxes))

    def clear_run(self):
        self.watcher = None
        self.requested = None
        self._final_pending = False
        self.last_scan = 0
        self.live.set(False)
        self._toggle_live()
        self.clear("Start a viscous run to monitor wall y+.")
        self.snapshot_note.set("Mesh spacing alone cannot provide calculated y+. Early flow solutions give provisional values.")

    def watch(self, directory, config, *, fresh=True):
        self.clear_run()
        solver = config.get("SOLVER", "").strip().upper()
        frequency = config.get("OUTPUT_WRT_FREQ", "configured output frequency")
        self.snapshot_note.set(f"Latest saved wall snapshot; SU2 write frequency: {frequency}. "
                               "Updates when new output is available, rather than every residual/history row. Early y+ can change as the flow converges.")
        if "EULER" in solver:
            self.clear("y+ is unavailable for an inviscid Euler run. Use a viscous solver to compute wall y+.")
            return
        products = {item.strip() for item in config.get("OUTPUT_FILES", "RESTART, PARAVIEW, SURFACE_CSV").strip("() ").split(",")}
        if "SURFACE_PARAVIEW_ASCII" not in products and not {"PARAVIEW", "SURFACE_CSV"}.issubset(products):
            self.clear("Enable surface output to monitor wall y+: ASCII surface VTK, or volume VTU with its matching surface CSV.")
            return
        self.watcher = WallSnapshotWatcher(directory, config, fresh=fresh)
        self.clear("Waiting for this run's first saved wall output. Previous run snapshots are not shown.")

    def refresh_snapshot(self, *, final=False):
        if self.watcher is None:
            return
        if self._loading:
            self._final_pending = self._final_pending or final
            return
        now = time.monotonic()
        if not final and now - self.last_scan < 1:
            return
        self.last_scan = now
        try:
            snapshot = self.watcher.poll()
        except OSError as exc:
            self.message.set(f"Waiting for accessible wall output: {exc}")
            return
        if snapshot is None:
            return
        if not final and snapshot == self.requested and self._signature is not None:
            return
        self.requested = snapshot
        self.load(snapshot[0], force=True, wall_only=True, keep_last=True)

    def _poll(self):
        super()._poll()
        if not self._loading and self._final_pending:
            self._final_pending = False
            self.refresh_snapshot(final=True)
