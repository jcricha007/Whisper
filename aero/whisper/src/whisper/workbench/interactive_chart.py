"""Interactive chart export shared by the Whisper plotting tools.

A PNG answers "what is the shape"; it cannot answer "what is the number at
this point". This module turns any chart the tools already draw with
matplotlib into a self-contained HTML file that can: hover-read the exact
coordinate under the cursor, snap that read-out to the nearest computed data
point, pin a point and measure the delta to a second one, box-zoom, and hide
individual curves.

The harvest step reads the finished :class:`matplotlib.axes.Axes` rather than
asking each tool to describe its own data twice, so a chart only has to be
drawn once — the drawing API and the ``draw_*`` functions in
the original plotting functions feed the PNG, the on-screen Tk canvas, and this
exporter from one definition.

The written HTML embeds its data and its script inline. There is no CDN, no
network access, and no Python needed to view it: it opens from a file:// path
in any browser, so a result can be committed or emailed and still be probed by
whoever receives it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from html import escape
import json
import math
import re
from pathlib import Path
from typing import Any, Callable


# Matplotlib line styles mapped to SVG stroke-dasharray patterns.
_DASH_PATTERNS: dict[str, str] = {
    "-": "",
    "solid": "",
    "--": "7,4",
    "dashed": "7,4",
    ":": "2,3",
    "dotted": "2,3",
    "-.": "9,3,2,3",
    "dashdot": "9,3,2,3",
}

# A marker-only artist with this many points or fewer is a callout (the
# maximum-area dot on the wing sweep), not a scatter series.
_CALLOUT_POINT_LIMIT = 4


@dataclass(frozen=True)
class ChartSeries:
    """One drawable element harvested from an axes.

    ``kind`` is one of ``line`` (a polyline, hover-readable), ``hline`` (a
    full-width horizontal reference at ``value``), ``band`` (a shaded
    full-width y range) or ``polygon`` (a closed filled outline in data
    coordinates, used by the planform view).
    """

    label: str
    kind: str
    x: tuple[float, ...] = ()
    y: tuple[float, ...] = ()
    value: float = 0.0
    upper: float = 0.0
    color: str = "#1f77b4"
    fill: str | None = None
    width: float = 2.0
    dash: str = ""
    marker: bool = False
    line: bool = True
    alpha: float = 1.0
    hoverable: bool = True

    def to_payload(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "label": self.label,
            "kind": self.kind,
            "color": self.color,
            "width": self.width,
            "dash": self.dash,
            "marker": self.marker,
            "line": self.line,
            "alpha": self.alpha,
            "hoverable": self.hoverable,
        }
        if self.kind in ("line", "polygon"):
            payload["x"] = [_clean(value) for value in self.x]
            payload["y"] = [_clean(value) for value in self.y]
        if self.kind in ("hline", "band"):
            payload["value"] = _clean(self.value)
        if self.kind == "band":
            payload["upper"] = _clean(self.upper)
        if self.fill is not None:
            payload["fill"] = self.fill
        return payload


@dataclass(frozen=True)
class ChartNote:
    """A text callout anchored to a data coordinate."""

    text: str
    x: float
    y: float
    dx: float = 6.0
    dy: float = -6.0

    def to_payload(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "x": _clean(self.x),
            "y": _clean(self.y),
            "dx": self.dx,
            "dy": self.dy,
        }


@dataclass
class ChartData:
    """Everything the HTML viewer needs to redraw and interrogate a chart."""

    title: str = ""
    x_label: str = ""
    y_label: str = ""
    x_limits: tuple[float, float] = (0.0, 1.0)
    y_limits: tuple[float, float] = (0.0, 1.0)
    invert_y: bool = False
    equal_aspect: bool = False
    series: list[ChartSeries] = field(default_factory=list)
    notes: list[ChartNote] = field(default_factory=list)
    subtitle: str = ""

    def to_payload(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "subtitle": self.subtitle,
            "x_label": self.x_label,
            "y_label": self.y_label,
            "x_limits": [_clean(value) for value in self.x_limits],
            "y_limits": [_clean(value) for value in self.y_limits],
            "invert_y": self.invert_y,
            "equal_aspect": self.equal_aspect,
            "series": [item.to_payload() for item in self.series],
            "notes": [note.to_payload() for note in self.notes],
        }


def _clean(value: Any) -> float:
    """Coerce to a JSON-safe float; non-finite values become 0.0."""

    number = float(value)
    return number if math.isfinite(number) else 0.0


def _to_hex(color: Any) -> str:
    from matplotlib.colors import to_hex

    try:
        return to_hex(color)
    except (ValueError, TypeError):
        return "#1f77b4"


def _coordinate_space(artist: Any, axes: Any) -> str | None:
    """Classify an artist's transform.

    ``data`` means both coordinates are physical. ``y_axis`` is the blended
    space matplotlib gives ``axhline``/``axhspan``: x spans the full axes
    width, y is a data value. Anything else is decoration this exporter does
    not model, and is skipped rather than drawn in the wrong place.
    """

    # A patch composes its own unit-shape transform on top of the axes one, so
    # ask for the data-level transform where the artist offers it.
    getter = getattr(artist, "get_data_transform", artist.get_transform)
    transform = getter()
    if transform is axes.transData:
        return "data"
    if transform is axes.get_yaxis_transform():
        return "y_axis"
    if transform is axes.get_xaxis_transform():
        return "x_axis"
    return None


def _is_visible_label(label: str) -> bool:
    """Matplotlib hides artists whose label starts with an underscore."""

    return bool(label) and not label.startswith("_")


def _harvest_line(line: Any, axes: Any) -> ChartSeries | None:
    space = _coordinate_space(line, axes)
    if space is None:
        return None

    x_values = [float(value) for value in line.get_xdata(orig=False)]
    y_values = [float(value) for value in line.get_ydata(orig=False)]
    if not x_values or not y_values:
        # A legend proxy such as ``axes.plot([], [], "ko", label=...)``.
        return None

    raw_label = str(line.get_label())
    label = raw_label if _is_visible_label(raw_label) else ""
    style = str(line.get_linestyle())
    marker = str(line.get_marker()) not in ("", "None", "none")
    has_line = style not in ("None", "none", "")
    color = _to_hex(line.get_color())
    alpha = 1.0 if line.get_alpha() is None else float(line.get_alpha())

    if space == "y_axis":
        return ChartSeries(
            label=label,
            kind="hline",
            value=y_values[0],
            color=color,
            width=float(line.get_linewidth()),
            dash=_DASH_PATTERNS.get(style, ""),
            alpha=alpha,
            hoverable=False,
        )
    if space != "data":
        return None

    callout = marker and not label and len(x_values) <= _CALLOUT_POINT_LIMIT
    return ChartSeries(
        label=label,
        kind="line",
        x=tuple(x_values),
        y=tuple(y_values),
        color=color,
        width=float(line.get_linewidth()),
        dash=_DASH_PATTERNS.get(style, ""),
        marker=marker,
        line=has_line,
        alpha=alpha,
        # A callout dot repeats a value already on its curve; letting it win
        # the nearest-point search would shadow the labelled curve under it.
        hoverable=not callout,
    )


def _harvest_patch(patch: Any, axes: Any) -> ChartSeries | None:
    from matplotlib.patches import Polygon, Rectangle

    space = _coordinate_space(patch, axes)
    if space is None or not isinstance(patch, (Polygon, Rectangle)):
        return None

    alpha = 1.0 if patch.get_alpha() is None else float(patch.get_alpha())
    face = patch.get_facecolor()
    fill = _to_hex(face) if patch.get_fill() else None
    edge_color = _to_hex(patch.get_edgecolor())
    raw_label = str(patch.get_label())
    label = raw_label if _is_visible_label(raw_label) else ""

    if isinstance(patch, Polygon):
        vertices = [(float(x), float(y)) for x, y in patch.get_xy()]
    else:
        box = patch.get_bbox()
        vertices = [
            (float(box.x0), float(box.y0)),
            (float(box.x1), float(box.y0)),
            (float(box.x1), float(box.y1)),
            (float(box.x0), float(box.y1)),
        ]

    if space == "y_axis":
        y_values = [point[1] for point in vertices]
        return ChartSeries(
            label=label,
            kind="band",
            value=min(y_values),
            upper=max(y_values),
            color=edge_color,
            fill=fill,
            alpha=alpha,
            hoverable=False,
        )
    if space != "data":
        return None

    return ChartSeries(
        label=label,
        kind="polygon",
        x=tuple(point[0] for point in vertices),
        y=tuple(point[1] for point in vertices),
        color=edge_color,
        fill=fill,
        width=float(patch.get_linewidth()),
        alpha=alpha,
        hoverable=False,
    )


def _harvest_notes(axes: Any) -> list[ChartNote]:
    notes: list[ChartNote] = []
    for text in axes.texts:
        content = text.get_text().strip()
        if not content:
            continue
        anchor = getattr(text, "xy", None)
        if anchor is None:
            anchor = text.get_position()
        offset = (6.0, -6.0)
        if str(getattr(text, "anncoords", "")) == "offset points":
            # Screen y grows downward in SVG; matplotlib offsets grow up.
            offset = (float(text.xyann[0]), -float(text.xyann[1]))
        notes.append(
            ChartNote(
                text=content,
                x=float(anchor[0]),
                y=float(anchor[1]),
                dx=offset[0],
                dy=offset[1],
            )
        )
    return notes


def harvest_axes(axes: Any, *, subtitle: str = "") -> ChartData:
    """Read a drawn matplotlib axes into a viewer-independent description."""

    # Limits an axes has not explicitly been given are only resolved when the
    # figure is rendered, and this may be harvested before any render happens.
    axes.autoscale_view()

    x_lower, x_upper = (float(value) for value in axes.get_xlim())
    y_lower, y_upper = (float(value) for value in axes.get_ylim())
    invert_y = y_lower > y_upper

    series: list[ChartSeries] = []
    for patch in axes.patches:
        harvested = _harvest_patch(patch, axes)
        if harvested is not None:
            series.append(harvested)
    for line in axes.get_lines():
        harvested = _harvest_line(line, axes)
        if harvested is not None:
            series.append(harvested)

    return ChartData(
        title=axes.get_title(),
        subtitle=subtitle,
        x_label=axes.get_xlabel(),
        y_label=axes.get_ylabel(),
        x_limits=(min(x_lower, x_upper), max(x_lower, x_upper)),
        y_limits=(min(y_lower, y_upper), max(y_lower, y_upper)),
        invert_y=invert_y,
        equal_aspect=str(axes.get_aspect()) in ("equal", "1.0"),
        series=series,
        notes=_harvest_notes(axes),
    )


def write_interactive_html(chart: ChartData, path: Path) -> Path:
    """Write ``chart`` as a standalone, dependency-free interactive page."""

    try:
        payload = json.dumps(chart.to_payload(), separators=(",", ":"), allow_nan=False)
    except ValueError as exc:
        raise ValueError("Chart cannot be exported because its display metadata contains a non-finite value.") from exc
    # ``</script>`` inside a JSON string would close the host element early.
    payload = payload.replace("</", "<\\/")
    replacements = {"__TITLE__": escape(chart.title or "Chart"), "__DATA__": payload}
    document = re.sub(r"__TITLE__|__DATA__", lambda match: replacements[match.group()], _HTML_TEMPLATE)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(document, encoding="utf-8")
    return path


def render_interactive_html(
    draw: Callable[[Any], None],
    path: Path,
    *,
    figsize: tuple[float, float] = (10.0, 6.0),
    subtitle: str = "",
) -> Path:
    """Draw onto an offscreen axes and export the result as interactive HTML.

    ``draw`` is the same callable the PNG writer and the Tk canvas use, so the
    three outputs cannot drift apart.
    """

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(figsize=figsize)
    try:
        draw(axes)
        return write_interactive_html(harvest_axes(axes, subtitle=subtitle), path)
    finally:
        plt.close(figure)


_HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root {
    --bg: #ffffff; --panel: #f4f6f9; --ink: #14181f; --muted: #5b6673;
    --line: #d3d9e2; --grid: #e6eaf0; --accent: #1f4e79; --pin: #b31b1b;
  }
  @media (prefers-color-scheme: dark) {
    :root {
      --bg: #0f1319; --panel: #161b22; --ink: #e6edf3; --muted: #97a3b1;
      --line: #2b3240; --grid: #1d232d; --accent: #58a6ff; --pin: #ff7b72;
    }
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 18px 20px 28px; background: var(--bg); color: var(--ink);
    font: 14px/1.45 -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
  }
  h1 { font-size: 17px; margin: 0 0 2px; font-weight: 620; }
  .subtitle { color: var(--muted); font-size: 12.5px; margin: 0 0 12px; }
  .bar { display: flex; flex-wrap: wrap; gap: 10px; align-items: center; margin-bottom: 10px; }
  button {
    font: inherit; font-size: 12.5px; padding: 4px 11px; border-radius: 6px;
    border: 1px solid var(--line); background: var(--panel); color: var(--ink); cursor: pointer;
  }
  button:hover { border-color: var(--accent); }
  label.toggle { font-size: 12.5px; color: var(--muted); display: inline-flex; gap: 5px; align-items: center; cursor: pointer; }
  .hint { color: var(--muted); font-size: 12px; margin-left: auto; }
  #wrap { position: relative; width: 100%; }
  svg { display: block; width: 100%; height: auto; touch-action: none; }
  .axis-line { stroke: var(--line); stroke-width: 1; }
  .grid-line { stroke: var(--grid); stroke-width: 1; }
  .tick-text { fill: var(--muted); font-size: 11px; }
  .axis-title { fill: var(--ink); font-size: 12.5px; }
  .note-text { fill: var(--muted); font-size: 11px; }
  .crosshair { stroke: var(--muted); stroke-width: 1; stroke-dasharray: 3,3; pointer-events: none; }
  .zoom-box { fill: var(--accent); fill-opacity: 0.12; stroke: var(--accent); stroke-width: 1; pointer-events: none; }
  #readout {
    margin-top: 10px; padding: 9px 12px; background: var(--panel); border: 1px solid var(--line);
    border-radius: 7px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12.5px; white-space: pre-wrap; min-height: 58px;
  }
  #readout .pinned { color: var(--pin); }
  #readout .dim { color: var(--muted); }
  #legend { display: flex; flex-wrap: wrap; gap: 6px 16px; margin-top: 11px; }
  .legend-item {
    display: inline-flex; align-items: center; gap: 7px; font-size: 12.5px;
    cursor: pointer; user-select: none; padding: 2px 4px; border-radius: 4px;
  }
  .legend-item:hover { background: var(--panel); }
  .legend-item.off { opacity: 0.38; text-decoration: line-through; }
  .swatch { width: 22px; height: 3px; border-radius: 2px; flex: none; }
  #tooltip {
    position: absolute; pointer-events: none; opacity: 0; transition: opacity 90ms linear;
    background: var(--panel); border: 1px solid var(--line); border-radius: 6px;
    padding: 6px 9px; font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 12px; white-space: pre; box-shadow: 0 4px 14px rgba(0,0,0,0.18); z-index: 5;
  }
</style>
</head>
<body>
<h1 id="chart-title"></h1>
<p class="subtitle" id="chart-subtitle"></p>
<div class="bar">
  <button id="reset-view">Reset view</button>
  <button id="clear-pin">Clear pin</button>
  <button id="download-csv">Download CSV</button>
  <label class="toggle"><input type="checkbox" id="snap-toggle" checked> Snap to computed points</label>
  <span class="hint">Drag to zoom &middot; double-click to reset &middot; click to pin a point &middot; click a legend entry to hide a curve</span>
</div>
<div id="wrap"><svg id="plot"></svg><div id="tooltip"></div></div>
<div id="readout"></div>
<div id="legend"></div>
<script id="chart-data" type="application/json">__DATA__</script>
<script>
(function () {
  "use strict";
  var NS = "http://www.w3.org/2000/svg";
  var data = JSON.parse(document.getElementById("chart-data").textContent);
  var svg = document.getElementById("plot");
  var wrap = document.getElementById("wrap");
  var tooltip = document.getElementById("tooltip");
  var readout = document.getElementById("readout");
  var legend = document.getElementById("legend");
  var snapToggle = document.getElementById("snap-toggle");

  var MARGIN = { top: 16, right: 22, bottom: 54, left: 78 };
  var HEIGHT_RATIO = 0.58;
  var SNAP_RADIUS = 34;

  var hidden = {};
  var view = null;
  var pinned = null;
  var hover = null;
  var drag = null;
  var geometry = null;

  function baseView() {
    return {
      x0: data.x_limits[0], x1: data.x_limits[1],
      y0: data.y_limits[0], y1: data.y_limits[1]
    };
  }

  // Six significant figures, trailing zeros removed: enough to read a
  // millimetre off a metre-scale span without printing float noise.
  function fmt(value) {
    if (!isFinite(value)) { return String(value); }
    if (value === 0) { return "0"; }
    var magnitude = Math.abs(value);
    if (magnitude >= 1e7 || magnitude < 1e-4) { return value.toExponential(5); }
    var text = value.toPrecision(6);
    if (text.indexOf(".") >= 0) { text = text.replace(/0+$/, "").replace(/\\.$/, ""); }
    return text;
  }

  function niceTicks(lower, upper, target) {
    var span = upper - lower;
    if (!(span > 0)) { return [lower]; }
    var rough = span / target;
    var magnitude = Math.pow(10, Math.floor(Math.log10(rough)));
    var normalised = rough / magnitude;
    var step = (normalised < 1.5 ? 1 : normalised < 3 ? 2 : normalised < 7 ? 5 : 10) * magnitude;
    var out = [];
    for (var v = Math.ceil(lower / step) * step; v <= upper + step * 1e-9; v += step) {
      out.push(Math.abs(v) < step * 1e-9 ? 0 : v);
    }
    return out;
  }

  function isHidden(index) { return hidden[index] === true; }

  function layout() {
    var width = Math.max(wrap.clientWidth || 900, 360);
    var height = Math.max(Math.round(width * HEIGHT_RATIO), 300);
    var plotWidth = width - MARGIN.left - MARGIN.right;
    var plotHeight = height - MARGIN.top - MARGIN.bottom;
    var current = { x0: view.x0, x1: view.x1, y0: view.y0, y1: view.y1 };

    if (data.equal_aspect && plotWidth > 0 && plotHeight > 0) {
      // Hold one metre in x equal to one metre in y, as the planform view
      // does on screen, by widening whichever axis is under-scaled.
      var spanX = current.x1 - current.x0;
      var spanY = current.y1 - current.y0;
      var unitsPerPixel = Math.max(spanX / plotWidth, spanY / plotHeight);
      var midX = (current.x0 + current.x1) / 2;
      var midY = (current.y0 + current.y1) / 2;
      var halfX = unitsPerPixel * plotWidth / 2;
      var halfY = unitsPerPixel * plotHeight / 2;
      current = { x0: midX - halfX, x1: midX + halfX, y0: midY - halfY, y1: midY + halfY };
    }

    var spanXFinal = current.x1 - current.x0 || 1;
    var spanYFinal = current.y1 - current.y0 || 1;
    return {
      width: width, height: height, plotWidth: plotWidth, plotHeight: plotHeight,
      viewX0: current.x0, viewX1: current.x1, viewY0: current.y0, viewY1: current.y1,
      toPixelX: function (x) { return MARGIN.left + (x - current.x0) / spanXFinal * plotWidth; },
      toPixelY: function (y) {
        var fraction = (y - current.y0) / spanYFinal;
        return data.invert_y
          ? MARGIN.top + fraction * plotHeight
          : MARGIN.top + plotHeight - fraction * plotHeight;
      },
      toDataX: function (px) { return current.x0 + (px - MARGIN.left) / plotWidth * spanXFinal; },
      toDataY: function (py) {
        var fraction = (py - MARGIN.top) / plotHeight;
        return current.y0 + (data.invert_y ? fraction : 1 - fraction) * spanYFinal;
      }
    };
  }

  function element(name, attributes) {
    var node = document.createElementNS(NS, name);
    for (var key in attributes) {
      if (Object.prototype.hasOwnProperty.call(attributes, key)) {
        node.setAttribute(key, attributes[key]);
      }
    }
    return node;
  }

  function render() {
    geometry = layout();
    var g = geometry;
    while (svg.firstChild) { svg.removeChild(svg.firstChild); }
    svg.setAttribute("viewBox", "0 0 " + g.width + " " + g.height);
    svg.setAttribute("width", g.width);
    svg.setAttribute("height", g.height);

    var clipId = "plot-clip";
    var defs = element("defs", {});
    var clip = element("clipPath", { id: clipId });
    clip.appendChild(element("rect", {
      x: MARGIN.left, y: MARGIN.top, width: g.plotWidth, height: g.plotHeight
    }));
    defs.appendChild(clip);
    svg.appendChild(defs);

    var xTicks = niceTicks(g.viewX0, g.viewX1, Math.max(4, Math.round(g.plotWidth / 110)));
    var yTicks = niceTicks(g.viewY0, g.viewY1, Math.max(4, Math.round(g.plotHeight / 60)));

    var grid = element("g", {});
    xTicks.forEach(function (value) {
      var px = g.toPixelX(value);
      grid.appendChild(element("line", {
        x1: px, x2: px, y1: MARGIN.top, y2: MARGIN.top + g.plotHeight, class: "grid-line"
      }));
    });
    yTicks.forEach(function (value) {
      var py = g.toPixelY(value);
      grid.appendChild(element("line", {
        x1: MARGIN.left, x2: MARGIN.left + g.plotWidth, y1: py, y2: py, class: "grid-line"
      }));
    });
    svg.appendChild(grid);

    var plot = element("g", { "clip-path": "url(#" + clipId + ")" });
    svg.appendChild(plot);

    data.series.forEach(function (item, index) {
      if (isHidden(index)) { return; }
      if (item.kind === "band") {
        var top = Math.min(g.toPixelY(item.value), g.toPixelY(item.upper));
        var bandHeight = Math.abs(g.toPixelY(item.upper) - g.toPixelY(item.value));
        plot.appendChild(element("rect", {
          x: MARGIN.left, y: top, width: g.plotWidth, height: bandHeight,
          fill: item.fill || item.color, "fill-opacity": item.alpha
        }));
      } else if (item.kind === "hline") {
        var py = g.toPixelY(item.value);
        plot.appendChild(element("line", {
          x1: MARGIN.left, x2: MARGIN.left + g.plotWidth, y1: py, y2: py,
          stroke: item.color, "stroke-width": item.width,
          "stroke-dasharray": item.dash, "stroke-opacity": item.alpha
        }));
      } else if (item.kind === "polygon") {
        var points = item.x.map(function (x, i) {
          return g.toPixelX(x) + "," + g.toPixelY(item.y[i]);
        }).join(" ");
        plot.appendChild(element("polygon", {
          points: points, fill: item.fill || "none", "fill-opacity": item.alpha,
          stroke: item.color, "stroke-width": item.width
        }));
      } else {
        if (item.line) {
          var path = item.x.map(function (x, i) {
            return (i ? "L" : "M") + g.toPixelX(x) + "," + g.toPixelY(item.y[i]);
          }).join(" ");
          plot.appendChild(element("path", {
            d: path, fill: "none", stroke: item.color, "stroke-width": item.width,
            "stroke-dasharray": item.dash, "stroke-opacity": item.alpha,
            "stroke-linejoin": "round", "stroke-linecap": "round"
          }));
        }
        if (item.marker) {
          item.x.forEach(function (x, i) {
            plot.appendChild(element("circle", {
              cx: g.toPixelX(x), cy: g.toPixelY(item.y[i]), r: 3.6, fill: item.color
            }));
          });
        }
      }
    });

    data.notes.forEach(function (note) {
      var text = element("text", {
        x: g.toPixelX(note.x) + note.dx, y: g.toPixelY(note.y) + note.dy, class: "note-text"
      });
      text.textContent = note.text;
      plot.appendChild(text);
    });

    var axes = element("g", {});
    axes.appendChild(element("line", {
      x1: MARGIN.left, x2: MARGIN.left + g.plotWidth,
      y1: MARGIN.top + g.plotHeight, y2: MARGIN.top + g.plotHeight, class: "axis-line"
    }));
    axes.appendChild(element("line", {
      x1: MARGIN.left, x2: MARGIN.left, y1: MARGIN.top, y2: MARGIN.top + g.plotHeight,
      class: "axis-line"
    }));
    xTicks.forEach(function (value) {
      var text = element("text", {
        x: g.toPixelX(value), y: MARGIN.top + g.plotHeight + 17,
        class: "tick-text", "text-anchor": "middle"
      });
      text.textContent = fmt(value);
      axes.appendChild(text);
    });
    yTicks.forEach(function (value) {
      var text = element("text", {
        x: MARGIN.left - 9, y: g.toPixelY(value) + 4,
        class: "tick-text", "text-anchor": "end"
      });
      text.textContent = fmt(value);
      axes.appendChild(text);
    });
    var xTitle = element("text", {
      x: MARGIN.left + g.plotWidth / 2, y: g.height - 12,
      class: "axis-title", "text-anchor": "middle"
    });
    xTitle.textContent = data.x_label;
    axes.appendChild(xTitle);
    var yTitle = element("text", {
      x: 16, y: MARGIN.top + g.plotHeight / 2, class: "axis-title", "text-anchor": "middle",
      transform: "rotate(-90 16 " + (MARGIN.top + g.plotHeight / 2) + ")"
    });
    yTitle.textContent = data.y_label;
    axes.appendChild(yTitle);
    svg.appendChild(axes);

    var overlay = element("g", { id: "overlay" });
    svg.appendChild(overlay);
    drawOverlay();
  }

  function drawOverlay() {
    var overlay = document.getElementById("overlay");
    if (!overlay) { return; }
    while (overlay.firstChild) { overlay.removeChild(overlay.firstChild); }
    var g = geometry;

    if (pinned) {
      overlay.appendChild(element("circle", {
        cx: g.toPixelX(pinned.x), cy: g.toPixelY(pinned.y), r: 5,
        fill: "none", stroke: "var(--pin)", "stroke-width": 2
      }));
    }
    if (hover) {
      var px = g.toPixelX(hover.x);
      var py = g.toPixelY(hover.y);
      overlay.appendChild(element("line", {
        x1: MARGIN.left, x2: MARGIN.left + g.plotWidth, y1: py, y2: py, class: "crosshair"
      }));
      overlay.appendChild(element("line", {
        x1: px, x2: px, y1: MARGIN.top, y2: MARGIN.top + g.plotHeight, class: "crosshair"
      }));
      if (hover.snapped) {
        overlay.appendChild(element("circle", {
          cx: px, cy: py, r: 5, fill: "none", stroke: hover.color, "stroke-width": 2.2
        }));
      }
    }
    if (drag && drag.active) {
      overlay.appendChild(element("rect", {
        x: Math.min(drag.x0, drag.x1), y: Math.min(drag.y0, drag.y1),
        width: Math.abs(drag.x1 - drag.x0), height: Math.abs(drag.y1 - drag.y0),
        class: "zoom-box"
      }));
    }
  }

  function nearestPoint(pixelX, pixelY) {
    var best = null;
    var g = geometry;
    data.series.forEach(function (item, index) {
      if (item.kind !== "line" || !item.hoverable || isHidden(index)) { return; }
      for (var i = 0; i < item.x.length; i += 1) {
        var dx = g.toPixelX(item.x[i]) - pixelX;
        var dy = g.toPixelY(item.y[i]) - pixelY;
        var distance = Math.sqrt(dx * dx + dy * dy);
        if (best === null || distance < best.distance) {
          best = {
            distance: distance, x: item.x[i], y: item.y[i],
            label: item.label, color: item.color
          };
        }
      }
    });
    return best;
  }

  function pointerPosition(event) {
    var rect = svg.getBoundingClientRect();
    var scale = geometry.width / rect.width;
    return {
      x: (event.clientX - rect.left) * scale,
      y: (event.clientY - rect.top) * scale
    };
  }

  function insidePlot(position) {
    return position.x >= MARGIN.left && position.x <= MARGIN.left + geometry.plotWidth
      && position.y >= MARGIN.top && position.y <= MARGIN.top + geometry.plotHeight;
  }

  function updateReadout() {
    var lines = [];
    if (hover) {
      var source = hover.snapped ? (hover.label || "nearest point") : "cursor";
      lines.push(
        "<strong>" + escapeHtml(source) + "</strong>   "
        + escapeHtml(data.x_label) + " = " + fmt(hover.x)
        + "   |   " + escapeHtml(data.y_label) + " = " + fmt(hover.y)
      );
    } else {
      lines.push("<span class='dim'>Move the cursor over the chart to read a coordinate.</span>");
    }
    if (pinned) {
      lines.push(
        "<span class='pinned'><strong>pinned</strong>   "
        + escapeHtml(pinned.label || "point") + "   "
        + fmt(pinned.x) + ", " + fmt(pinned.y) + "</span>"
      );
      if (hover) {
        lines.push(
          "<span class='dim'>delta to pin   &Delta;x = " + fmt(hover.x - pinned.x)
          + "   &Delta;y = " + fmt(hover.y - pinned.y) + "</span>"
        );
      }
    } else {
      lines.push("<span class='dim'>Click a point to pin it and measure deltas against it.</span>");
    }
    readout.innerHTML = lines.join("<br>");
  }

  function escapeHtml(text) {
    return String(text).replace(/[&<>"]/g, function (character) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[character];
    });
  }

  function updateTooltip(position) {
    if (!hover) { tooltip.style.opacity = 0; return; }
    var rect = svg.getBoundingClientRect();
    var scale = rect.width / geometry.width;
    var text = (hover.snapped && hover.label ? hover.label + "\\n" : "")
      + fmt(hover.x) + ", " + fmt(hover.y);
    tooltip.textContent = text;
    tooltip.style.opacity = 1;
    var left = position.x * scale + 14;
    var top = position.y * scale + 14;
    if (left + tooltip.offsetWidth > rect.width) { left = position.x * scale - tooltip.offsetWidth - 14; }
    if (top + tooltip.offsetHeight > rect.height) { top = position.y * scale - tooltip.offsetHeight - 14; }
    tooltip.style.left = left + "px";
    tooltip.style.top = top + "px";
  }

  svg.addEventListener("pointermove", function (event) {
    var position = pointerPosition(event);
    if (drag) {
      drag.x1 = position.x;
      drag.y1 = position.y;
      drag.active = Math.abs(drag.x1 - drag.x0) > 4 || Math.abs(drag.y1 - drag.y0) > 4;
      drawOverlay();
      return;
    }
    if (!insidePlot(position)) {
      hover = null;
      drawOverlay();
      updateReadout();
      tooltip.style.opacity = 0;
      return;
    }
    var candidate = snapToggle.checked ? nearestPoint(position.x, position.y) : null;
    if (candidate && candidate.distance <= SNAP_RADIUS) {
      hover = {
        x: candidate.x, y: candidate.y, label: candidate.label,
        color: candidate.color, snapped: true
      };
    } else {
      hover = {
        x: geometry.toDataX(position.x), y: geometry.toDataY(position.y),
        label: "", color: "var(--muted)", snapped: false
      };
    }
    drawOverlay();
    updateReadout();
    updateTooltip(position);
  });

  svg.addEventListener("pointerleave", function () {
    hover = null;
    tooltip.style.opacity = 0;
    drawOverlay();
    updateReadout();
  });

  svg.addEventListener("pointerdown", function (event) {
    var position = pointerPosition(event);
    if (!insidePlot(position)) { return; }
    drag = { x0: position.x, y0: position.y, x1: position.x, y1: position.y, active: false };
    svg.setPointerCapture(event.pointerId);
  });

  svg.addEventListener("pointerup", function (event) {
    if (!drag) { return; }
    var wasActive = drag.active;
    var box = drag;
    drag = null;
    try { svg.releasePointerCapture(event.pointerId); } catch (error) { /* no capture */ }
    if (wasActive) {
      var x0 = geometry.toDataX(Math.min(box.x0, box.x1));
      var x1 = geometry.toDataX(Math.max(box.x0, box.x1));
      var yA = geometry.toDataY(box.y0);
      var yB = geometry.toDataY(box.y1);
      view = { x0: x0, x1: x1, y0: Math.min(yA, yB), y1: Math.max(yA, yB) };
      render();
      return;
    }
    if (hover) {
      pinned = { x: hover.x, y: hover.y, label: hover.snapped ? hover.label : "cursor" };
      drawOverlay();
      updateReadout();
    }
  });

  svg.addEventListener("dblclick", function () {
    view = baseView();
    render();
  });

  document.getElementById("reset-view").addEventListener("click", function () {
    view = baseView();
    render();
  });
  document.getElementById("clear-pin").addEventListener("click", function () {
    pinned = null;
    drawOverlay();
    updateReadout();
  });
  snapToggle.addEventListener("change", function () {
    hover = null;
    drawOverlay();
    updateReadout();
  });

  document.getElementById("download-csv").addEventListener("click", function () {
    var rows = [["series", "x", "y"]];
    data.series.forEach(function (item) {
      if (item.kind !== "line") { return; }
      var label = item.label || "(unlabelled)";
      item.x.forEach(function (x, i) { rows.push([label, x, item.y[i]]); });
    });
    var csv = rows.map(function (row) {
      return row.map(function (cell) {
        var text = String(cell);
        return /[",\\n]/.test(text) ? '"' + text.replace(/"/g, '""') + '"' : text;
      }).join(",");
    }).join("\\n");
    var blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
    var link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = (data.title || "chart").replace(/[^A-Za-z0-9._-]+/g, "_") + ".csv";
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    URL.revokeObjectURL(link.href);
  });

  function buildLegend() {
    legend.innerHTML = "";
    data.series.forEach(function (item, index) {
      if (!item.label) { return; }
      var entry = document.createElement("span");
      entry.className = "legend-item";
      var swatch = document.createElement("span");
      swatch.className = "swatch";
      swatch.style.background = item.color;
      if (item.dash) { swatch.style.background = "repeating-linear-gradient(90deg," + item.color + " 0 5px, transparent 5px 9px)"; }
      var text = document.createElement("span");
      text.textContent = item.label;
      entry.appendChild(swatch);
      entry.appendChild(text);
      entry.addEventListener("click", function () {
        hidden[index] = !isHidden(index);
        entry.classList.toggle("off", isHidden(index));
        hover = null;
        render();
        updateReadout();
      });
      legend.appendChild(entry);
    });
  }

  document.getElementById("chart-title").textContent = data.title;
  var subtitle = document.getElementById("chart-subtitle");
  subtitle.textContent = data.subtitle;
  if (!data.subtitle) { subtitle.style.display = "none"; }
  document.title = data.title || "Chart";

  view = baseView();
  buildLegend();
  render();
  updateReadout();
  window.addEventListener("resize", render);
})();
</script>
</body>
</html>
"""
