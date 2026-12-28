"""Private pvpython entry point; never imported into WHISPER's Python runtime."""
import json
import importlib.util
import math
import os
from pathlib import Path
import sys

def serve(directory):
    from paraview import simple as pv

    unit_spec = importlib.util.spec_from_file_location("whisper_field_units", Path(__file__).with_name("paraview_units.py"))
    units = importlib.util.module_from_spec(unit_spec)
    unit_spec.loader.exec_module(units)
    field_units = units.field_units
    source_spec = importlib.util.spec_from_file_location("whisper_sources", Path(__file__).with_name("paraview_sources.py"))
    sources = importlib.util.module_from_spec(source_spec)
    source_spec.loader.exec_module(sources)
    spec = importlib.util.spec_from_file_location("whisper_probe_worker", Path(__file__).with_name("paraview_probe.py"))
    helpers = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helpers)
    tracer = None
    pv._DisableFirstRenderCameraReset()
    reader = None
    section = None
    loaded = None
    source_pin = None
    section_kind = None
    view = pv.CreateView("RenderView")
    view.ViewSize = [960, 600]
    view.UseColorPaletteForBackground = 0
    view.Background = [20/255, 26/255, 36/255]
    view.OrientationAxesVisibility = 1
    # pvpython replaces sys.stdin with a non-iterable VTK capture object.
    commands = os.fdopen(os.dup(0), "r", encoding="utf-8")
    replies = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    for line in commands:
        request = json.loads(line)
        try:
            size = request.get("size", [960, 600])
            if (not isinstance(size, list) or len(size) != 2
                    or any(type(v) is not int or not 1 <= v <= 8192 for v in size)):
                raise ValueError("Render size must contain two integer dimensions from 1 to 8192 pixels")
            view.ViewSize = size
            if tracer is not None:
                pv.Delete(tracer)
                tracer = None
            path = request["path"]
            revision = sources.revision(path)
            comparing = request.get("comparison") and revision is not None
            if (path, revision) != loaded:
                if section is not None:
                    pv.Delete(section)
                    section = None
                if reader is not None:
                    pv.Delete(reader)
                    reader = None
                loaded = None
                source_pin = sources.pin(path) if comparing else None
                reader = pv.OpenDataFile(path)
                if reader is None:
                    raise ValueError("ParaView could not create a reader for this dataset")
                section = None
                loaded = (path, revision)
            elif comparing and source_pin is None:
                source_pin = sources.pin(path)
            reader.UpdatePipeline()
            times = list(getattr(reader, "TimestepValues", []))
            time = float(request.get("time", times[-1] if times else 0))
            if not math.isfinite(time) or (times and time not in times):
                raise ValueError("Select an available dataset time")
            reader.UpdatePipeline(time)
            view.ViewTime = time
            fields = []
            for association, arrays in (("POINTS", reader.PointData), ("CELLS", reader.CellData)):
                for name in arrays.keys():
                    fields.append({"association": association, "name": name,
                                   "components": arrays[name].GetNumberOfComponents(), "units": field_units(path, name)})
            bounds = reader.GetDataInformation().GetBounds()
            if len(bounds) != 6 or any(not math.isfinite(v) for v in bounds) or any(bounds[i] > bounds[i+1] for i in (0, 2, 4)):
                raise ValueError("The selected result contains no renderable geometry")
            pv.HideAll(view)
            source = reader
            mode = request.get("mode", "Surface")
            if mode.startswith(("Slice ", "Clip ")):
                axis = "XYZ".index(mode[-1])
                fraction = float(request.get("slice", 50)) / 100
                if not 0 <= fraction <= 1:
                    raise ValueError("Slice position must be between 0 and 100 percent")
                kind = mode.split()[0]
                if section is not None and section_kind != kind:
                    pv.Delete(section)
                    section = None
                if section is None:
                    section = pv.Slice(Input=reader) if kind == "Slice" else pv.Clip(Input=reader)
                    section_kind = kind
                if kind == "Slice":
                    section.SliceType = "Plane"
                    plane = section.SliceType
                else:
                    section.ClipType = "Plane"
                    plane = section.ClipType
                origin = [(bounds[i] + bounds[i+1]) / 2 for i in (0, 2, 4)]
                origin[axis] = bounds[2*axis] + fraction * (bounds[2*axis+1] - bounds[2*axis])
                plane.Origin = origin
                plane.Normal = [int(i == axis) for i in range(3)]
                section.UpdatePipeline(time)
                source = section
            if mode == "Streamlines":
                selected = request.get("field")
                if not selected or selected[0] != "POINTS":
                    raise ValueError("Select a point-associated velocity vector for streamlines")
                tracer = helpers.create_streamlines(pv, reader, selected[1], request.get("seed", [0,0,0]),
                    request.get("radius", .1), request.get("length", 1), time)
                source = tracer
            probe_result = None
            if request.get("probe") is not None:
                selected = request.get("field")
                if not selected:
                    raise ValueError("Select a field before probing")
                probe_result = helpers.sample_point(pv, reader, request["probe"], time,
                                                   association=selected[0], field=selected[1])
            pv.SetActiveSource(source)
            display = pv.Show(source, view)
            display.Representation = "Surface With Edges" if mode == "Mesh edges" else "Surface"
            field = request.get("field")
            for representation in view.Representations:
                if hasattr(representation, "SetScalarBarVisibility"):
                    representation.SetScalarBarVisibility(view, False)
            if field:
                association, name = field
                if not any(f["association"] == association and f["name"] == name for f in fields):
                    raise ValueError("Selected field is unavailable at this time")
                components = next(f["components"] for f in fields if f["association"] == association and f["name"] == name)
                pv.ColorBy(display, (association, name, "Magnitude") if components > 1 else (association, name))
                limits = request.get("color_range")
                if limits is None:
                    display.RescaleTransferFunctionToDataRange(False, True)
                else:
                    if len(limits) != 2 or not all(math.isfinite(float(v)) for v in limits) or limits[0] >= limits[1]:
                        raise ValueError("Color minimum must be less than maximum")
                    pv.GetColorTransferFunction(name).RescaleTransferFunction(*limits)
                    pv.GetOpacityTransferFunction(name).RescaleTransferFunction(*limits)
                display.SetScalarBarVisibility(view, True)
                legend = pv.GetScalarBar(pv.GetColorTransferFunction(name), view)
                legend.Title = f"{name} [{field_units(path, name)}]"
            else:
                # Fresh readers can expose NONE, unsupported by ColorBy(None).
                display.SetScalarColoring(None, 0)
            # Absolute camera controls make repeated requests deterministic.
            center = [(bounds[i] + bounds[i+1]) / 2 for i in (0, 2, 4)]
            extent = max(bounds[i+1] - bounds[i] for i in (0, 2, 4)) or 1
            yaw = math.radians(float(request.get("yaw", 45)))
            pitch = math.radians(float(request.get("pitch", 25)))
            zoom = float(request.get("zoom", 1))
            if not all(math.isfinite(v) for v in (yaw, pitch, zoom)) or not 0.05 <= zoom <= 20:
                raise ValueError("Invalid camera controls")
            view.CameraFocalPoint = center
            view.CameraPosition = [center[0] + extent * math.cos(pitch)*math.cos(yaw),
                                   center[1] + extent * math.cos(pitch)*math.sin(yaw),
                                   center[2] + extent * math.sin(pitch)]
            view.CameraViewUp = [0, 0, 1]
            view.ResetCamera()
            view.GetActiveCamera().Dolly(zoom)
            pan = request.get("pan", [0, 0])
            if (not isinstance(pan, list) or len(pan) != 2 or any(isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n) or abs(n) > 10 for n in pan)):
                raise ValueError("Invalid camera pan")
            camera = view.GetActiveCamera()
            position, focal = list(camera.GetPosition()), list(camera.GetFocalPoint())
            distance = math.sqrt(sum((a-b)**2 for a,b in zip(focal, position)))
            right = [-math.sin(yaw), math.cos(yaw), 0]
            up = [-math.sin(pitch)*math.cos(yaw), -math.sin(pitch)*math.sin(yaw), math.cos(pitch)]
            span = 2 * distance * math.tan(math.radians(camera.GetViewAngle()) / 2)
            offset = [span * (-pan[0] * size[0]/size[1] * right[i] + pan[1] * up[i]) for i in range(3)]
            view.CameraPosition = [position[i]+offset[i] for i in range(3)]
            view.CameraFocalPoint = [focal[i]+offset[i] for i in range(3)]
            output = directory / (str(int(request["id"])) + ".png")
            pv.SaveScreenshot(str(output), view, ImageResolution=size)
            if revision != sources.revision(path):
                loaded = None
                raise ValueError("Dataset or configuration changed while rendering. Reopen the result.")
            result = {"id": request["id"], "image": str(output), "fields": fields,
                      "source_pin": source_pin, "source_revision": revision,
                      "times": times, "time": time, "path": path, "mode": mode, "field": field, "color_range": request.get("color_range"), "probe": probe_result, "units": field_units(path, field[1]) if field else ""}
        except Exception as exc:
            result = {"id": request["id"], "error": str(exc)}
        print("WHISPER_FRAME " + json.dumps(result), file=replies, flush=True)


if __name__ == "__main__":
    serve(Path(sys.argv[1]))
