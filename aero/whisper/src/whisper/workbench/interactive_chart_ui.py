"""Reusable Tkinter chart panel with a hover coordinate read-out.

The panel wraps the embedded matplotlib canvas the tools already used and adds
the three things a static image cannot give: the standard navigation toolbar
(pan, box zoom, back/forward, save), a cursor that snaps to the nearest
computed data point and reports its exact coordinate, and a pinned reference
point so two points on the sweep can be compared without arithmetic.

It takes a ``draw`` callable of the same shape the PNG writers use — one that
paints a chart onto a :class:`matplotlib.axes.Axes` — so a tool describes each
chart exactly once.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from .interactive_chart import ChartData, harvest_axes, write_interactive_html


# How near the cursor has to be, in screen pixels, before the read-out locks
# onto a computed point instead of reporting the free cursor position.
SNAP_RADIUS_PX = 40.0

HOVER_MARKER_COLOR = "#111111"
PIN_MARKER_COLOR = "#b31b1b"


@dataclass(frozen=True)
class ChartPoint:
    """A coordinate the read-out is currently reporting."""

    x: float
    y: float
    label: str
    snapped: bool


class ChartPanel:
    """An interactive chart embedded in a Tk container."""

    def __init__(
        self,
        master: Any,
        *,
        figsize: tuple[float, float] = (10.0, 6.0),
        dpi: int = 100,
        hint: str = "",
        compact: bool = False,
        dark: bool = False,
        toolbar_parent: Any = None,
    ) -> None:
        import tkinter as tk
        from tkinter import ttk

        from matplotlib.backends.backend_tkagg import (
            FigureCanvasTkAgg,
            NavigationToolbar2Tk,
        )
        from matplotlib.figure import Figure

        self.dark, self.compact = dark, compact
        self.frame = ttk.Frame(master)
        self.readout_var = tk.StringVar(value="Move the cursor over the chart to read a coordinate.")

        self._figure = Figure(figsize=figsize, dpi=dpi)
        self._axes = self._figure.add_subplot(111)
        self._canvas = FigureCanvasTkAgg(self._figure, master=self.frame)
        self._widget = self._canvas.get_tk_widget()

        toolbar_row = ttk.Frame(toolbar_parent if toolbar_parent is not None else self.frame)
        toolbar_row.pack(side="right" if toolbar_parent is not None else "top", fill="x")
        self._toolbar = NavigationToolbar2Tk(self._canvas, toolbar_row, pack_toolbar=False)
        self._toolbar.update()
        if compact:
            for label, command in (("Fit", self._toolbar.home), ("Pan", self._toolbar.pan),
                                   ("Zoom", self._toolbar.zoom), ("Export", self.save_image)):
                ttk.Button(toolbar_row, text=label, command=command).pack(side="left", padx=2)
        else:
            self._toolbar.pack(side="left")
        self.clear_pin_button = ttk.Button(toolbar_row, text="Clear pin", command=self.clear_pin)
        if not compact:
            self.clear_pin_button.pack(side="left", padx=(10, 0))
        if hint:
            ttk.Label(toolbar_row, text=hint).pack(
                side="right", padx=(10, 4)
            )

        readout = ttk.Label(
            self.frame,
            textvariable=self.readout_var,
            anchor="w",
            justify="left",
            padding=(8, 5),
            relief="groove",
        )
        # Allocate fixed-height readout space before the expanding canvas so
        # compact View panels do not pack the cursor readout out of sight.
        readout.pack(side="bottom", fill="x", pady=(4, 0))
        self._widget.pack(fill="both", expand=True)
        for family in ("Consolas", "Menlo", "Courier"):
            try:
                readout.configure(font=(family, 10))
                break
            except Exception:  # pragma: no cover - font availability varies
                continue

        self._chart: ChartData | None = None
        self._hover_series: list[tuple[str, Any]] = []
        self._pinned: ChartPoint | None = None
        self._hovered: ChartPoint | None = None
        self._background: Any = None
        self._marker: Any = None
        self._pin_marker: Any = None
        self._annotation: Any = None

        self._canvas.mpl_connect("motion_notify_event", self._on_motion)
        self._canvas.mpl_connect("axes_leave_event", self._on_leave)
        self._canvas.mpl_connect("figure_leave_event", self._on_leave)
        self._canvas.mpl_connect("button_press_event", self._on_click)
        self._canvas.mpl_connect("draw_event", self._on_draw)
        self.frame.bind("<Destroy>", self._on_destroy, add="+")

    def _on_destroy(self, event: Any) -> None:
        if event.widget is self.frame:
            from .workflow_ui import dispose_canvas

            dispose_canvas(self._canvas)
            # Release the Tk-backed canvas, toolbar and variable on the GUI
            # thread, before a later worker can collect this closed panel.
            self._hover_series.clear()
            for name in ("_canvas", "_figure", "_axes", "_toolbar", "_widget",
                         "readout_var", "_background", "_marker", "_pin_marker",
                         "_annotation", "clear_pin_button", "frame"):
                setattr(self, name, None)

    # -- public API ----------------------------------------------------------

    def draw(self, draw: Callable[[Any], None]) -> None:
        """Repaint the chart and rebuild the hover index."""

        import numpy as np

        self._figure.clear()
        self._axes = self._figure.add_subplot(111)
        draw(self._axes)
        if self.dark:
            self._figure.set_facecolor("#141a24")
            self._axes.set_facecolor("#141a24")
            self._axes.tick_params(colors="#e4eaf0")
            for item in (*self._axes.texts, self._axes.title, self._axes.xaxis.label, self._axes.yaxis.label):
                item.set_color("#e4eaf0")
            for spine in self._axes.spines.values():
                spine.set_color("#687483")
            legend = self._axes.get_legend()
            if legend is not None:
                legend.get_frame().set_facecolor("#202833")
                for item in legend.get_texts():
                    item.set_color("#e4eaf0")
        # Recompute margins on resize as well as on the initial draw.
        self._figure.set_layout_engine("tight")

        # Harvest before the cursor artists exist so they never reach an export.
        self._chart = harvest_axes(self._axes)
        self._hover_series = [
            (item.label, np.column_stack((item.x, item.y)))
            for item in self._chart.series
            if item.kind == "line" and item.hoverable and item.x
        ]

        self._add_cursor_artists()
        self._pinned = None
        self._hovered = None
        self._background = None
        self._canvas.draw_idle()
        self._update_readout()

    def save_image(self):
        self._toolbar.save_figure()

    @property
    def chart(self) -> ChartData | None:
        """The harvested description of the chart currently displayed."""

        return self._chart

    def write_html(self, path: Path, *, subtitle: str = "") -> Path | None:
        """Export exactly what is on screen as an interactive HTML page."""

        if self._chart is None:
            return None
        return write_interactive_html(replace(self._chart, subtitle=subtitle), path)

    def clear_pin(self) -> None:
        self._pinned = None
        if self._pin_marker is not None:
            self._pin_marker.set_visible(False)
        self._canvas.draw_idle()
        self._update_readout()

    # -- cursor --------------------------------------------------------------

    def _add_cursor_artists(self) -> None:
        (self._marker,) = self._axes.plot(
            [],
            [],
            marker="o",
            markersize=10,
            markerfacecolor="none",
            markeredgecolor="#f4f6fa" if self.dark else HOVER_MARKER_COLOR,
            markeredgewidth=2.0,
            linestyle="None",
            zorder=20,
            visible=False,
            label="_hover_cursor",
        )
        (self._pin_marker,) = self._axes.plot(
            [],
            [],
            marker="o",
            markersize=11,
            markerfacecolor="none",
            markeredgecolor=PIN_MARKER_COLOR,
            markeredgewidth=2.2,
            linestyle="None",
            zorder=21,
            visible=False,
            label="_pin_marker",
        )
        self._annotation = self._axes.annotate(
            "",
            xy=(0.0, 0.0),
            xytext=(12, 12),
            textcoords="offset points",
            fontsize=9,
            zorder=22,
            visible=False,
            bbox={"boxstyle": "round,pad=0.35", "facecolor": "#ffffe0", "edgecolor": "#999999"},
        )

    def _on_draw(self, _event: Any) -> None:
        try:
            self._background = self._canvas.copy_from_bbox(self._figure.bbox)
        except Exception:  # pragma: no cover - backend without blit support
            self._background = None

    def _blit(self) -> None:
        if self._background is None:
            self._canvas.draw_idle()
            return
        try:
            self._canvas.restore_region(self._background)
            for artist in (self._pin_marker, self._marker, self._annotation):
                if artist is not None and artist.get_visible():
                    self._axes.draw_artist(artist)
            self._canvas.blit(self._figure.bbox)
        except Exception:  # pragma: no cover - fall back to a full redraw
            self._canvas.draw_idle()

    def _nearest(self, pixel_x: float, pixel_y: float) -> tuple[float, float, str, float] | None:
        import numpy as np

        best: tuple[float, float, str, float] | None = None
        for label, points in self._hover_series:
            # Gaps in a CFD history (or a resetting iteration axis) must not
            # cause argmin to select a NaN instead of a nearby recorded point.
            points = points[np.isfinite(points).all(axis=1)]
            if not len(points):
                continue
            pixels = self._axes.transData.transform(points)
            distances = np.hypot(pixels[:, 0] - pixel_x, pixels[:, 1] - pixel_y)
            index = int(np.argmin(distances))
            distance = float(distances[index])
            if best is None or distance < best[3]:
                best = (float(points[index, 0]), float(points[index, 1]), label, distance)
        return best

    def _on_motion(self, event: Any) -> None:
        if event.inaxes is not self._axes or event.xdata is None:
            self._on_leave(event)
            return

        nearest = self._nearest(event.x, event.y)
        if nearest is not None and nearest[3] <= SNAP_RADIUS_PX:
            self._hovered = ChartPoint(nearest[0], nearest[1], nearest[2], True)
        else:
            self._hovered = ChartPoint(float(event.xdata), float(event.ydata), "", False)

        point = self._hovered
        if self._marker is not None:
            self._marker.set_data([point.x], [point.y])
            self._marker.set_visible(point.snapped)
        if self._annotation is not None:
            self._annotation.xy = (point.x, point.y)
            self._annotation.set_text(self._point_text(point))
            self._annotation.set_visible(True)
        self._blit()
        self._update_readout()

    def _on_leave(self, _event: Any) -> None:
        self._hovered = None
        if self._marker is not None:
            self._marker.set_visible(False)
        if self._annotation is not None:
            self._annotation.set_visible(False)
        self._blit()
        self._update_readout()

    def _on_click(self, event: Any) -> None:
        # Left click only, and not while a toolbar tool owns the drag.
        if event.button != 1 or self._toolbar.mode:
            return
        if self._hovered is None:
            return
        self._pinned = self._hovered
        if self._pin_marker is not None:
            self._pin_marker.set_data([self._pinned.x], [self._pinned.y])
            self._pin_marker.set_visible(True)
        self._canvas.draw_idle()
        self._update_readout()

    # -- read-out ------------------------------------------------------------

    def _point_text(self, point: ChartPoint) -> str:
        lead = f"{point.label}\n" if point.snapped and point.label else ""
        return f"{lead}{_number(point.x)}, {_number(point.y)}"

    def _update_readout(self) -> None:
        if self.compact:
            if self._pinned is None:
                self.clear_pin_button.pack_forget()
            else:
                self.clear_pin_button.pack(side="left", padx=(10, 0))
        if self._chart is None:
            self.readout_var.set("No chart drawn yet.")
            return
        x_label = self._chart.x_label or "x"
        y_label = self._chart.y_label or "y"

        if self._hovered is None:
            line = "Move the cursor over the chart to read a coordinate."
        else:
            source = (
                (self._hovered.label or "nearest point")
                if self._hovered.snapped
                else "cursor"
            )
            line = (
                f"{source}   {x_label} = {_number(self._hovered.x)}"
                f"   |   {y_label} = {_number(self._hovered.y)}"
            )

        if self._pinned is None:
            line += "    ·    click a point to pin it"
        else:
            line += (
                f"\npinned {self._pinned.label or 'point'}"
                f"   {_number(self._pinned.x)}, {_number(self._pinned.y)}"
            )
            if self._hovered is not None:
                line += (
                    f"   |   Δx = {_number(self._hovered.x - self._pinned.x)}"
                    f"   Δy = {_number(self._hovered.y - self._pinned.y)}"
                )
        self.readout_var.set(line)


def _number(value: float) -> str:
    """Six significant figures — enough to read a millimetre off a metre."""

    return f"{value:.6g}"
