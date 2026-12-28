"""Check what ParaView rendered in both panes, independently of pending controls."""


import argparse
import json
from pathlib import Path

from .paraview_sources import pin, revision
from .paraview_view_state import validate_state


def comparison_status(expected, left, right):
    if left is None or right is None:
        return "Unverified. Both panes must finish rendering."
    field = expected["field"]
    if field is None or expected["color_range"] is None:
        return "Unverified. Select a field and a fixed color range."
    signatures = []
    for state, result in (left, right):
        if result.get("source_revision") is not None:
            try:
                if result["source_revision"] != revision(result["path"]):
                    return "Unverified. A displayed source changed. Reopen the dataset."
            except (ValueError, OSError):
                return "Unverified. A displayed source is unavailable."
        if result["field"] != field:
            return "Unverified. The field or point/cell association differs."
        if result["color_range"] != expected["color_range"]:
            return "Unverified. The fixed color ranges differ."
        if result["times"]:
            if expected["time"] is None or result["time"] != expected["time"] or result["time"] not in result["times"]:
                return "Unverified. Choose the same explicit dataset time."
        elif expected["time"] is not None:
            return "Unverified. A steady dataset cannot supply the selected time."
        if state != expected or result["mode"] != expected["mode"]:
            return "Unverified. View settings changed. Reopen Compare with the desired settings."
        arrays = [f for f in result["fields"] if [f["association"], f["name"]] == field]
        if len(arrays) != 1:
            return "Unverified. The selected array is missing or ambiguous."
        units = result.get("units")
        if not units or units == "units unspecified" or arrays[0].get("units") != units:
            return "Unverified. Field units are missing or inconsistent."
        signatures.append((units, arrays[0]["components"]))
    if signatures[0] != signatures[1]:
        return "Unverified. The units or number of field components differ."
    units, _ = signatures[0]
    return (f"Matched display settings for {field[1]} [{units}]. "
            "Check coordinate frames and physical alignment. Each pane fits its own bounds.")


def save_comparison(destination, expected, left, right):
    """Save a small, portable view preset plus both ordered source identities."""
    state = validate_state(expected)
    status = comparison_status(state, left, right)
    if not status.startswith("Matched"):
        raise ValueError(status)
    if Path(destination).is_symlink():
        raise ValueError("Choose a new comparison file.")
    target = Path(destination).resolve()
    sources = []
    for _, frame in (left, right):
        if not frame.get("source_pin") or not frame.get("source_revision"):
            raise ValueError("Both comparison panes must display a pinned VTU.")
        path = Path(frame["path"]).resolve()
        parent = path.parent
        if parent.name == "native_case":
            run = parent.parent
            sealed = run.parent if run.name == "source" and (run.parent / "pressure.json").exists() else run
            if target.is_relative_to(sealed):
                raise ValueError("Save outside the retained solver run or pressure packet.")
        if target in (path, path.with_name("case.cfg")):
            raise ValueError("Choose a separate file.")
        sources.append(frame["source_pin"])
    record = dict(state, comparison=dict(format="whisper-vtu-pair-v1", sources=sources, units=left[1]["units"],
                                        scope="Ordered file identities and view settings. Check frame alignment separately."))
    raw = json.dumps(record, indent=2, allow_nan=False)
    if len(raw.encode("utf-8")) > 65536:
        raise ValueError("View preset exceeds 64 KiB.")
    with target.open("x", encoding="utf-8") as stream:
        stream.write(raw)
    return record


def verify_sources(record, left, right):
    """Verify explicitly provided datasets. The record itself cannot supply paths."""
    path = Path(record)
    if path.stat().st_size > 65536:
        raise ValueError("View preset exceeds 64 KiB.")
    data = json.loads(path.read_text(encoding="utf-8"))
    state = validate_state(data)
    meta = data.get("comparison")
    if (not isinstance(meta, dict) or meta.get("format") != "whisper-vtu-pair-v1"
            or not state["field"] or not state["color_range"]):
        raise ValueError("Expected a VTU comparison and fixed view.")
    originals = [revision(left), revision(right)]
    if (meta.get("sources") != [pin(left), pin(right)]
            or originals != [revision(left), revision(right)]):
        raise ValueError("Dataset order, volume or configuration differs from the saved comparison.")
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Check the two files against a saved WHISPER comparison.")
    parser.add_argument("record", type=Path)
    parser.add_argument("left", type=Path)
    parser.add_argument("right", type=Path)
    args = parser.parse_args()
    try:
        verify_sources(args.record, args.left, args.right)
        print("Both VTU sources and companion configuration identities match the recorded order.")
    except (ValueError, OSError, KeyError, TypeError) as exc:
        parser.error(str(exc))
