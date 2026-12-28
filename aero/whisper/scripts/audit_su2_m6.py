"""Cross-check SU2 M6 Cp with a separate VTK plane cut and a raw tap reader."""
import argparse
import csv
from pathlib import Path

import numpy as np
import vtk
from vtk.util.numpy_support import vtk_to_numpy

from whisper.qualification.su2_m6 import TAPS, review
from whisper.qualification.m6_references import compare_sections, finest_forces, read_surfaces


def workbench_check(pilot, report):
    """Replay production advice on reviewed data without changing the M6 score."""
    from whisper.workbench.cfd_resources import memory_plan
    from whisper.workbench.cfd_results import read_result_table
    from whisper.workbench.cfd_run import parse_config
    from whisper.workbench.results_readiness import review_table
    from whisper.qualification.capture import digest

    config = (pilot / "reporting.cfg").read_text(encoding="utf-8-sig")
    mesh = report["boundary_balance"]
    counts = dict(cells=mesh["volume_cells"], nodes=mesh["volume_nodes"])
    plan = memory_plan(counts, config)
    table = read_result_table(pilot / "history.csv", config=parse_config(config))
    if len(table.rows) != report["rows"] or digest(pilot / "reporting.cfg") != report["configuration_sha256"]:
        raise ValueError("Workbench input does not match reviewed M6 run")
    result = review_table(table)
    loads = result["metrics"]["forces"]
    return dict(variant=report["variant"], receipt_sha256=report["receipt_sha256"], **counts,
                working_set_bytes=plan["working_set_bytes"], commit_bytes=plan["commit_bytes"],
                window=result["criteria"]["samples"], cd_change_counts=loads["CD"]["mean_change_counts"],
                cd_range_counts=loads["CD"]["tail_range_counts"], cmy_change=loads["CMy"]["mean_change"],
                cmy_range=loads["CMy"]["tail_range"], force_check=next(
                    row["status"] for row in result["checks"] if row["key"] == "forces"),
                warnings=" | ".join(result["warnings"]))


def cut_values(reader, eta):
    from whisper.qualification.m6_surface import SEMISPAN
    plane = vtk.vtkPlane()
    plane.SetNormal(0, 1, 0)
    plane.SetOrigin(0, eta * SEMISPAN, 0)
    cutter = vtk.vtkCutter()
    cutter.SetInputConnection(reader.GetOutputPort())
    cutter.SetCutFunction(plane)
    cutter.SetOutputPointsPrecision(vtk.vtkAlgorithm.DOUBLE_PRECISION)
    cutter.GenerateTrianglesOff()
    cutter.Update()
    cut = cutter.GetOutput()
    x, _, z = vtk_to_numpy(cut.GetPoints().GetData()).astype(float).T
    cp = vtk_to_numpy(cut.GetPointData().GetArray("Pressure_Coefficient"))
    return x, z, cp, plane.GetOrigin()[1]


def span_probe(reader, raw):
    """Hold the observed x/c fixed while sampling neighboring cuts. No rescoring."""
    from whisper.qualification.m6_drag import profile
    from whisper.qualification.m6_surface import SEMISPAN
    for station, eta, tap in ((5, .90, 45), (7, .99, 36)):
        row, = raw[(raw[:, 0] == station) & (raw[:, 1] == tap)]
        for offset in (-.004, -.002, 0., .002, .004):
            section = profile(*cut_values(reader, eta+offset))
            u = section["upper"]
            if not u[0, 0] <= row[2] <= u[-1, 0]:
                raise ValueError("Missing support for neighboring cut")
            yield dict(eta=eta, tap=tap, x=row[2], cp_exp=row[-1], sample_eta=eta+offset,
                       dy_mm=offset*SEMISPAN*1000, cp=np.interp(row[2], u[:, 0], u[:, -1]))


def audit(pilot, report, *, profiles=None, regions=None, sizes=None, wedge=None, probes=None,
          port_study=None, pitch=False, inboard=False, tip_wall=None):
    reader = vtk.vtkXMLUnstructuredGridReader()
    reader.SetFileName(str(pilot / "surface_flow.vtu"))
    reader.Update()
    raw = np.array([list(map(float, line.split())) for line in (pilot / TAPS).read_text().splitlines()
                    if line.strip() and line.strip()[0].isdigit()])
    if probes is not None:
        probes.extend(span_probe(reader, raw))
    rows = []
    for n, frac in enumerate([.20, .44, .65, .80, .90, .96, .99], 1):
        x, z, cp, y = cut_values(reader, frac)
        if profiles is not None:
            from whisper.qualification.m6_drag import profile
            profiles.append(profile(x, z, cp, y))
        chord = np.ptp(x)
        x = (x - x.min()) / chord
        for side, sign in [("upper", 1), ("lower", -1)]:
            mask = sign*z >= 0
            idx = np.argsort(x[mask])
            samples = raw[(raw[:, 0] == n) & (sign*raw[:, 3] >= 0)]
            samples = samples[np.argsort(samples[:, 2])]
            expected = next(s for s in report["sections"] if s["eta"] == frac and s["side"] == side)
            np.testing.assert_array_equal(samples[:, [2,4]], np.array(expected["taps"])[:, :2])
            pred = np.interp(samples[:, 2], x[mask][idx], cp[mask][idx], left=np.nan, right=np.nan)
            height = np.interp(samples[:, 2], x[mask][idx], z[mask][idx] / chord,
                               left=np.nan, right=np.nan)
            err = pred - samples[:, 4]
            if not np.isfinite(pred).all() or (np.max(abs(err)) <= .30 and np.sqrt(np.mean(err**2)) <= .15) != expected["passed"]:
                raise ValueError("Independent section decision disagreement")
            for sample, v, h, (_, obs, primary) in zip(samples, pred, height, expected["taps"], strict=True):
                rows.append([frac, side, int(sample[1]), sample[2], obs, primary, primary-obs,
                             sample[3], h, chord, v, abs(v-primary)])
    maximum = max(row[-1] for row in rows)
    if maximum > .0001:
        raise ValueError(f"Investigate VTK agreement {maximum}")
    if regions is not None:
        from whisper.qualification.m6_drag import pressure_regions
        grid = reader.GetOutput()
        cells = grid.GetCells()
        offsets = vtk_to_numpy(cells.GetOffsetsArray())
        conn = vtk_to_numpy(cells.GetConnectivityArray())
        faces = [conn[offsets[:-1][np.diff(offsets) == width, None] + np.arange(width)]
                 for width in np.unique(np.diff(offsets))]
        points = vtk_to_numpy(grid.GetPoints().GetData()).astype(float)
        if sizes is not None and report["variant"].startswith("cad-"):
            from whisper.qualification.m6_registration import local_sizes
            if len(faces) != 1 or faces[0].shape[1] != 3:
                raise ValueError("Expected triangular CAD surface")
            sizes.extend(local_sizes(points, faces[0], inboard=inboard))
        values = vtk_to_numpy(grid.GetPointData().GetArray("Pressure_Coefficient")).astype(float)
        if tip_wall is not None:
            yplus, shear = (vtk_to_numpy(grid.GetPointData().GetArray(k)).astype(float)
                            for k in ("Y_Plus", "Skin_Friction_Coefficient"))
            tip_wall[report["variant"]] = points, values, yplus, shear
        loads = report["surface_loads"]
        if port_study is not None:
            from whisper.qualification.m6_drag import local_drag
            from whisper.qualification.m6_ports import aperture_check
            observations, apertures, windows, skins = port_study
            variant = report["variant"]
            if variant.startswith("cad-"):
                apertures.extend(aperture_check(variant, points, faces, values, profiles, observations))
            windows.extend(dict(variant=variant, **row) for row in local_drag(
                points, faces, values, loads["reference_area_m2"], loads["pressure"]["CD"], profiles))
            from whisper.qualification.m6_shock import CONTROL, TRIALS
            if variant == CONTROL or variant in TRIALS:
                if variant in skins:
                    raise ValueError("Duplicate fixed-skin solution")
                skins[variant] = (points, faces[0], values)
        if wedge is not None and report["variant"] in (
                "cad-outer-recovery-trailing-wake", "cad-closure", "cad-series-fixed", "cad-series-interior",
                "cad-series-interior2", "cad-series-tip", "cad-series-tip-core",
                "cad-series-tip-core2", "cad-series-tip-normal"):
            wedge[report["variant"]] = (points, faces[0], values, loads["reference_area_m2"],
                                        loads["pressure"]["CD"])
        regions.extend(pressure_regions(points, faces, values, loads["reference_area_m2"],
                                        loads["pressure"]["CD"], profiles,
                                        expected_pitch=loads["pressure"]["CMy"] if pitch else None))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--sections", type=Path)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--checkpoints", type=Path)
    parser.add_argument("--layers", type=Path)
    parser.add_argument("--workbench", type=Path, help="Replay 3D memory and steady load advice on matched runs")
    parser.add_argument("--references", type=Path, nargs=2, metavar=("TMR_DIRECTORY", "OUTPUT_CSV"))
    parser.add_argument("--forces", type=Path, nargs=2, metavar=("TMR_DIRECTORY", "OUTPUT_CSV"))
    parser.add_argument("--flow-controls", type=Path,
                        help="Compare the three matched flow recipes on TMR reference dimensions")
    parser.add_argument("--pressure", type=Path, nargs=2, metavar=("REGIONS", "SECTIONS"),
                        help="Pressure contributions and paired sections relative to the first capture")
    parser.add_argument("--inboard-sizes", action="store_true",
                        help="Also measure the upper 16–24 percent span recovery zone during registration")
    parser.add_argument("--pitch", action="store_true",
                        help="Add nodal pressure moments, the 20%% recovery window with --registration, "
                             "and pitch.csv beside --series or --sensitivity")
    parser.add_argument("--sensitivity", type=Path, help="Compare matched CAD cases to a supplied control")
    parser.add_argument("--sensitivity-base", default="cad-refined", help="Matched control variant")
    parser.add_argument("--sensitivity-pair", nargs=2, action="append", default=[],
                        metavar=("CONTROL", "CASE"), help="Append a matched comparison with another control")
    parser.add_argument("--mass-history", type=Path, help="Summarize native marker histories when available")
    parser.add_argument("--registration", type=Path, nargs=2, metavar=("TABLES", "OUTPUT_DIRECTORY"),
                        help="Check tap coordinates and compare reference pressure on each SU2 profile")
    parser.add_argument("--wedge", type=Path, help="Split pressure changes on the fixed-connectivity pair")
    parser.add_argument("--core-recovery", type=Path, help="Partition the fixed-surface change in pressure loads")
    parser.add_argument("--tip-wall", type=Path, help="Pair y+ and skin friction at unchanged tip vertices")
    parser.add_argument("--port-scans", type=Path, help="Verify B1 records and evaluate the fixed-skin trials")
    parser.add_argument("--station-five", type=Path, help="Check station 5 records without the fixed-skin study")
    parser.add_argument("--series", type=Path, help="Branch changes for C/M/F/F2/F4 or C/M/F/X in order")
    parser.add_argument("--section-geometry", action="store_true",
                        help="Compare aft thickness with NASA root sections in the registration folder")
    parser.add_argument("captures", type=Path, nargs="+")
    args = parser.parse_args()
    if args.inboard_sizes and not args.registration:
        parser.error("--inboard-sizes needs --registration")
    if args.pitch and not args.pressure:
        parser.error("--pitch needs --pressure")
    if args.tip_wall and not args.core_recovery:
        parser.error("--tip-wall needs --core-recovery")
    if (args.wedge or args.core_recovery) and not args.pressure:
        parser.error("Fixed-connectivity comparisons need --pressure")
    if args.sensitivity_pair and not args.sensitivity:
        parser.error("--sensitivity-pair needs --sensitivity")
    if args.section_geometry and not args.registration:
        parser.error("--section-geometry needs --registration")
    if (args.port_scans or args.station_five) and not args.registration:
        parser.error("Port checks need --registration")
    if args.port_scans and args.station_five:
        parser.error("Choose one port study")
    port_study = None
    if args.registration and not (args.pressure and args.references):
        parser.error("--registration needs --references and --pressure")
    results = []
    sections = []
    summary = []
    checkpoints = []
    layers = []
    comparisons = []
    regions, paired = [], []
    baseline = None
    matched = {}
    wedge = {} if args.wedge or args.core_recovery else None
    tip_wall = {} if args.tip_wall else None
    marker_rows, workbench_rows = [], []
    registration_rows, field_rows, rise_rows, size_rows, extra = [], [], [], [], []
    if args.registration:
        from whisper.qualification.m6_registration import experiments, pair_check, registration, compare_fields, recovery
        from whisper.qualification.m6_registration import aft_geometry, nasa_sections, port_offsets
        tables, folder = args.registration
        offsets, geometry, windows, span_rows = [], [], [], []
        experimental = experiments(args.captures[0]/TAPS, tables)
        extra = [(folder/"tap-pairs.csv", list(pair_check(experimental))),
                 (folder/"registration.csv", registration_rows),
                 (folder/"pressure-fields.csv", field_rows), (folder/"recovery.csv", rise_rows),
                 (folder/"spacing.csv", size_rows), (folder/"ports.csv", offsets)]
        if args.port_scans or args.station_five:
            from whisper.qualification.m6_ports import original_records, station_five, adjacent_pairs
            apertures, loads_by_window, skins = [], [], {}
            port_study = (experimental, apertures, loads_by_window, skins)
            extra.extend([(folder/"agard.csv", list(original_records(args.port_scans or args.station_five, experimental))),
                          (folder/"apertures.csv", apertures), (folder/"local-drag.csv", loads_by_window)])
            if args.station_five:
                from whisper.qualification.m6_ports import coordinate_check, nose_bounds, shock_bracket
                from whisper.qualification.m6_decision import MAX_PEAK
                coordinates, bounds = [], []
                extra.extend([(folder/"station5.csv", list(station_five(experimental))),
                              (folder/"nose-bounds.csv", bounds),
                              (folder/"station5-samples.csv", coordinates),
                              (folder/"pairs.csv", adjacent_pairs(experimental))])
        if args.section_geometry:
            from whisper.qualification.m6_registration import upper_windows
            root_sections = nasa_sections(tables)
            extra.append((folder/"geometry.csv", geometry))
            extra.append((folder/"windows.csv", windows))
            extra.append((folder/"span.csv", span_rows))
    references = read_surfaces(args.references[0]) if args.references else {}
    forces = finest_forces(args.forces[0]) if args.forces else []
    for pilot in args.captures:
        report = review(pilot)
        profiles, parts, sizes, probes = [], [], [], []
        rows = audit(pilot, report, profiles=profiles if args.pressure else None,
                     regions=parts if args.pressure else None, sizes=sizes if args.registration else None,
                     wedge=wedge, probes=probes if args.section_geometry else None, port_study=port_study,
                     pitch=args.pitch, inboard=args.inboard_sizes, tip_wall=tip_wall)
        label = report["variant"] + ("-extended" if report["extended"] else "")
        if report["matched"]:
            label += "-matched"
            key = report["variant"]
            if report["recipe"] != "tunnel":
                label += "-" + report["recipe"]
                key += "-" + report["recipe"]
                if args.port_scans or args.wedge or args.core_recovery:
                    parser.error("Wedge and interior comparisons require the original tunnel recipe")
            if report["jst_fourth"] != .02:
                key += "-jst01"
                label += "-jst01"
            if key in matched:
                raise ValueError(f"Duplicate matched control {key}")
            matched[key] = report
            if args.workbench:
                workbench_rows.append(workbench_check(pilot, report))
        if report["threads"] is not None:
            label += f"-{report['threads']}t"
        if any(row[0] == label for row in summary):
            raise ValueError(f"Duplicate run label {label}")
        if "marker_mass" in report:
            mass = report["marker_mass"]
            marker_rows.append(dict(variant=label, rows=report["rows"], units=mass["units"],
                                    **mass["final"], max_abs_tail=mass["max_abs_tail_kg_s"]))
        if args.pressure:
            from whisper.qualification.m6_drag import section_drag
            if args.registration:
                registration_rows.extend(registration(label, profiles, experimental))
                offsets.extend(port_offsets(label, profiles, references, experimental))
                if args.section_geometry:
                    geometry.extend(aft_geometry(label, profiles, root_sections))
                    windows.extend(upper_windows(label, profiles, references, inboard=args.pitch))
                    span_rows.extend(dict(variant=label, **row) for row in probes)
                if args.station_five:
                    section = list(coordinate_check(label, profiles, experimental))
                    bounds.append(nose_bounds(section, MAX_PEAK))
                    coordinates.extend(section)
                field_rows.extend(compare_fields(label, profiles, references))
                rise_rows.extend(recovery(label, profiles, references, inboard=args.pitch))
                size_rows.extend(dict(variant=label, **row) for row in sizes)
            regions.extend(dict(variant=label, **part) for part in parts)
            if baseline is None:
                baseline = profiles
            else:
                for a, b in zip(baseline, profiles, strict=True):
                    paired.extend(dict(reference=summary[0][0], variant=label, **row)
                                  for row in section_drag(a, b))
        if references:
            comparisons.extend(compare_sections(label, report["sections"], references))
        print(label, len(rows), "branch samples, max VTK delta", max(r[-1] for r in rows))
        results.extend([[label, *r] for r in rows])
        for row in report["checkpoints"]:
            checkpoints.append(dict(variant=label, threads=report["threads"] or "default", **row))
        wall, loads = report["wall"], report["surface_loads"]
        layers.extend(dict(variant=label, **row) for row in wall.get("prism_stacks", []))
        summary.append([label, report["mesh_sha256"], report["receipt_sha256"],
                        report["rows"], report["drag_converged"], report["preliminary_history_passed"],
                        report["passed_sections"], *report["y_plus_range"], wall["mean"],
                        wall["fraction_le_one"], min(row["fraction_le_one"] for row in wall["intervals"]),
                        report["cl"], report["cd"], report["cmy"], loads["pressure"]["CD"],
                        loads["friction"]["CD"], loads["max_absolute_difference"], max(r[-1] for r in rows),
                        report["boundary_balance"]["imbalance_fraction"], report["density_drop"],
                        " ".join(report["history_failures"])])
        for section in report["sections"]:
            peak = max(section["taps"], key=lambda t: abs(t[2]-t[1]))
            sections.append([label, section["eta"], section["side"],
                             section["samples"], section["coverage"], section["rmse"],
                             section["peak"], peak[0], section["passed"]])
    changes = []
    if args.series:
        from whisper.qualification.m6_family import tap_changes
        extra.append((args.series, list(tap_changes(list(matched.values())))))
    if args.pitch and (args.series or args.sensitivity):
        from whisper.qualification.m6_drag import pitch_budget
        output = (args.series or args.sensitivity).with_name("pitch.csv")
        if args.tip_wall:
            from whisper.qualification.m6_interior import TIP_CORE
            if TIP_CORE not in matched:
                parser.error("--tip-wall needs the matched first tip volume trial")
            parent = matched[TIP_CORE]
            budgets = list(pitch_budget([parent]))
            budgets.extend(list(pitch_budget([parent, trial]))[-1]
                           for name, trial in matched.items() if name != TIP_CORE)
        else:
            budgets = list(pitch_budget(matched.values()))
        extra.append((output, budgets))
    if args.flow_controls:
        from whisper.qualification.m6_registration import flow_controls
        extra.append((args.flow_controls, list(flow_controls(list(matched.values())))))
    if args.port_scans:
        from whisper.qualification.m6_shock import factor_effects
        extra.append((folder/"effects.csv", list(factor_effects(skins, matched))))
    if args.core_recovery:
        from whisper.qualification.m6_interior import CONTROL, VARIANT, FINER, TIP, TIP_CORE, TIP_FINER, pressure_change
        from whisper.qualification.m6_tip_normal import TIP_NORMAL
        from whisper.qualification.m6_drag import sensitivity
        pairs = []
        if TIP_CORE in matched and TIP in matched:
            pairs.append((TIP, TIP_CORE))
        for trial in (TIP_FINER, TIP_NORMAL):
            if trial in matched:
                pairs.append((TIP_CORE, trial))
        if VARIANT in matched or FINER in matched:
            pairs.append((CONTROL, VARIANT))
            if FINER in matched:
                pairs.extend([(VARIANT, FINER), (CONTROL, FINER)])
        if not pairs or not all(k in matched and k in wedge for pair in pairs for k in pair):
            parser.error("--core-recovery needs each matched fixed-surface control and interior capture")
        changes = []
        for a, b in pairs:
            if not sensitivity(matched[a], matched[b])["equal_budget"]:
                parser.error("--core-recovery requires equal final iteration counts")
            before, after = [matched[k]["surface_loads"]["pressure"]["CMy"] for k in (a, b)]
            label = dict(control=a, trial=b) if len(pairs) > 1 else {}
            changes.extend(dict(**label, **row) for row in pressure_change(
                wedge[a], wedge[b], after-before, tip=b in (TIP_CORE, TIP_FINER, TIP_NORMAL)))
        extra.append((args.core_recovery, changes))
        if args.tip_wall:
            from whisper.qualification.m6_tip_normal import wall_response
            trials = (TIP_CORE, TIP_FINER, TIP_NORMAL)
            if set(trials) != set(matched) or len(args.captures) != len(trials):
                parser.error("--tip-wall needs only the matched tip volume control, second volume and wall trials")
            extra.append((args.tip_wall, [dict(variant=k, **row) for k in trials
                                          for row in wall_response(tip_wall[TIP_CORE], tip_wall[k])]))
    if args.wedge:
        from whisper.qualification.m6_drag import sensitivity, wedge_effect
        parent, trial = "cad-outer-recovery-trailing-wake", "cad-closure"
        if not all(key in matched and key in wedge for key in (parent, trial)):
            parser.error("--wedge needs both matched parent and wedge captures")
        change = sensitivity(matched[parent], matched[trial])
        extra.append((args.wedge, [{**change, **wedge_effect(wedge[parent], wedge[trial])}]))
    if args.sensitivity:
        from whisper.qualification.m6_drag import sensitivity
        if args.sensitivity_base not in matched:
            raise ValueError(f"Sensitivity needs the matched {args.sensitivity_base} control")
        changes = [sensitivity(matched[args.sensitivity_base], value) for key, value in matched.items()
                   if key != args.sensitivity_base]
        for control, case in args.sensitivity_pair:
            if control == case or control not in matched or case not in matched:
                parser.error("Sensitivity comparison requires two distinct matched captures")
            changes.append(sensitivity(matched[control], matched[case]))
    if args.registration:
        if args.station_five:
            extra.append((folder/"shock-bracket.csv", list(shock_bracket(offsets))))
        from whisper.qualification.m6_registration import pressure_budget
        extra.append((folder/"pressure-budget.csv", list(pressure_budget(regions))))
        folder.mkdir(parents=True, exist_ok=False)
    for path, data in [*extra, (args.checkpoints, checkpoints), (args.layers, layers), (args.sensitivity, changes),
                       (args.mass_history, marker_rows),
                       (args.workbench, workbench_rows),
                       (args.forces and args.forces[1], forces),
                       (args.pressure and args.pressure[0], regions),
                       (args.pressure and args.pressure[1], paired),
                       (args.references and args.references[1], comparisons)]:
        if path:
            if not data:
                raise ValueError(f"No data for {path}")
            with path.open("x", newline="", encoding="utf-8") as f:
                out = csv.DictWriter(f, fieldnames=list(data[0]), lineterminator="\n")
                out.writeheader()
                out.writerows(data)
    if args.summary:
        with args.summary.open("x", newline="", encoding="utf-8") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(["variant", "mesh_sha256", "receipt_sha256", "rows", "drag_converged",
                          "preliminary_history_passed", "passed_sections", "yplus_min", "yplus_max",
                          "yplus_area_mean", "fraction_le_one", "worst_bin_fraction_le_one", "CL", "CD",
                          "CMy", "pressure_CD", "friction_CD", "max_load_delta", "max_cut_delta",
                          "estimated_imbalance_fraction", "density_drop", "history_failures"])
            out.writerows(summary)
    if args.sections:
        with args.sections.open("x", newline="", encoding="utf-8") as f:
            out = csv.writer(f, lineterminator="\n")
            out.writerow(["variant", "eta", "side", "samples", "coverage", "rmse",
                          "peak_abs_error", "peak_x_over_c", "passed"])
            out.writerows(sections)
    with args.output.open("x", newline="", encoding="utf-8") as f:
        out = csv.writer(f)
        out.writerow(["variant", "eta", "side", "tap", "x_over_c", "experiment", "su2",
                      "error", "experiment_z_over_c", "mesh_z_over_c", "mesh_chord_m",
                      "vtk_cut", "abs_cut_delta"])
        out.writerows(results)


if __name__ == "__main__":
    main()
