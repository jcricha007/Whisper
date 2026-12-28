"""Decision, native-field integrity and UI tests. Manufactured fixtures are not CFD evidence."""

import os
import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner
from whisper.qualification.capture import seal
from whisper.qualification.cli import app
from whisper.qualification.native_plate import PlatePlan
from whisper.qualification.native_wing import (
    WingPlan,
    acquire_wing,
    history_evidence,
    inspect_wing,
)
from whisper.qualification.plate_grid import config_text
from whisper.qualification.plate_qualification import inspect_plate_qualification
from whisper.qualification.wing_case import (
    FULL_SEMISPAN,
    REFERENCE_SEMISPAN,
    case_files,
    foam_file,
)
from whisper.qualification.wing_fields import mesh_data, scalar_field, wall_evidence


def test_plate_outlet_matches_reynolds_state_and_preserves_legacy():
    legacy = config_text(12000)
    pressure = config_text(12000, "pressure-outlet")
    matched = config_text(12000, "pressure-outlet-first-order-sa")
    assert (
        "MARKER_FAR= ( inlet, top, outlet )" in legacy
        and "MARKER_OUTLET=" not in legacy
    )
    assert "MARKER_OUTLET= ( outlet, 114454.64925972116 )" in pressure
    assert pressure.replace("MUSCL_TURB= YES", "MUSCL_TURB= NO") == matched
    assert (
        "REF_AREA= 2.0" in matched
        and "MARKER_HEATFLUX= ( viscous_solid, 0.0 )" in matched
    )
    assert PlatePlan.model_validate({"iterations": 12000}).recipe == "legacy-farfield"
    with pytest.raises(ValueError):
        config_text(100, "unreviewed")


def test_wing_recipe_preserves_reference_frame_and_runtime_bounds(tmp_path):
    files = case_files()
    assert float(
        __import__("re").search(r"Aref ([^;]+);", files["system/controlDict"]).group(1)
    ) == pytest.approx(1.15315084119231)
    assert REFERENCE_SEMISPAN < FULL_SEMISPAN
    assert "nSurfaceLayers 28" in files["system/snappyHexMeshDict"]
    assert (
        "nSurfaceLayers 12"
        in case_files(wall_treatment="wall_function")["system/snappyHexMeshDict"]
    )
    assert (
        "layerFields" in files["system/snappyHexMeshDict"]
        and "transonic yes" in files["system/fvSolution"]
    )
    for patch in ("wing", "farfield", "symmetry"):
        assert patch in files["0/U"]
    with pytest.raises(ValueError):
        WingPlan(runtime={"root": "relative"})
    with pytest.raises(ValueError):
        WingPlan(runtime={"root": "/opt/openfoam"}, surface_level=7)
    with pytest.raises(ValueError, match="inside Ubuntu"):
        acquire_wing(
            tmp_path / "must-not-exist",
            WingPlan(runtime={"mode": "wsl", "root": "/opt/openfoam"}),
        )
    assert not (tmp_path / "must-not-exist").exists()


@pytest.fixture
def manufactured_wing(tmp_path):
    # Format/coverage fixture only; intentionally not a closed fluid mesh.
    case = tmp_path / "case"
    mesh = case / "constant/polyMesh"
    mesh.mkdir(parents=True)
    points = []
    faces = []
    for i in range(100):
        a = FULL_SEMISPAN * i / 100
        b = FULL_SEMISPAN * (i + 1) / 100
        points.extend([(0, a, 0), (1, a, 0), (1, b, 0), (0, b, 0)])
        faces.append([4 * i + j for j in range(4)])
    entries = {
        "points": (
            "vectorField",
            str(len(points))
            + "("
            + "".join("(" + " ".join(map(str, p)) + ")" for p in points)
            + ")",
        ),
        "faces": (
            "faceList",
            "100(" + "".join("4(" + " ".join(map(str, f)) + ")" for f in faces) + ")",
        ),
        "owner": ("labelList", "100(" + " ".join(map(str, range(100))) + ")"),
        "neighbour": ("labelList", "0()"),
        "boundary": (
            "polyBoundaryMesh",
            "3(wing {type wall; startFace 0; nFaces 100;} farfield {type patch; startFace 100; nFaces 0;} symmetry {type symmetryPlane; startFace 100; nFaces 0;})",
        ),
    }
    for name, (cls, body) in entries.items():
        (mesh / name).write_text(foam_file(name, body, cls))
    for time in ("0", "40"):
        (case / time).mkdir()

    def scalar(name, wall, internal="uniform 0", dimensions="[0 0 0 0 0 0 0]"):
        (case / name).write_text(
            foam_file(
                name,
                f"dimensions {dimensions}; internalField {internal}; boundaryField {{wing {{{wall}}} farfield {{type calculated; value uniform 0;}} symmetry {{type symmetryPlane;}}}}",
                "volScalarField",
            )
        )

    scalar("0/nSurfaceLayers", "type fixedValue; value uniform 12;")
    scalar("40/yPlus", "type calculated; value uniform 0.5;")
    centres = (
        "nonuniform List<vector> 100("
        + "".join(f"(0.5 {FULL_SEMISPAN * (i + 0.5) / 100} 0.001)" for i in range(100))
        + ")"
    )
    (case / "40/C").write_text(
        foam_file(
            "C",
            f"dimensions [0 1 0 0 0 0 0]; internalField {centres}; boundaryField {{wing {{type calculated; value uniform (0 0 0);}} farfield {{type calculated; value uniform (0 0 0);}} symmetry {{type symmetryPlane;}}}}",
            "volVectorField",
        )
    )
    return case, scalar


def test_complete_measured_layers_and_tip_bins_are_required(manufactured_wing):
    case, write = manufactured_wing
    report = wall_evidence(case, time="40")
    assert report["passed"] and report["coverage_complete"]
    assert len(report["rows"]) == 100 and report["rows"][0][
        "first_cell_height_m"
    ] == pytest.approx(0.001)
    assert report["regions"][-1]["faces"] == 1
    values = [12] * 99 + [0]
    write(
        "0/nSurfaceLayers",
        "type fixedValue; value nonuniform List<scalar> 100("
        + " ".join(map(str, values))
        + ");",
    )
    report = wall_evidence(case, time="40")
    assert not report["passed"] and not report["regions"][-1]["passed"]
    assert report["regions"][0]["layer_area_fraction"] == pytest.approx(0.99)
    # Requested dictionary counts never substitute for a missing native field.
    (case / "0/nSurfaceLayers").unlink()
    with pytest.raises(ValueError, match="Missing"):
        wall_evidence(case, time="40")


def test_fractional_layer_counts_and_detached_fields_are_refused(manufactured_wing):
    case, write = manufactured_wing
    write("0/nSurfaceLayers", "type fixedValue; value uniform 10.5;")
    with pytest.raises(ValueError, match="integers"):
        wall_evidence(case, time="40")
    write("0/nSurfaceLayers", "type fixedValue; value nonuniform List<scalar> 1(12);")
    with pytest.raises(ValueError, match="count"):
        wall_evidence(case, time="40")
    write("0/nSurfaceLayers", "type fixedValue; value uniform 12;")
    (case / "40/polyMesh").mkdir()
    (case / "40/polyMesh/points").write_text("changed")
    with pytest.raises(ValueError, match="overrides"):
        wall_evidence(case, time="40")


def test_zero_gradient_pressure_uses_same_mesh_owner_only(manufactured_wing):
    case, write = manufactured_wing
    write(
        "40/p",
        "type zeroGradient;",
        internal="nonuniform List<scalar> 100("
        + " ".join(str(100 + i) for i in range(100))
        + ")",
        dimensions="[1 -1 -2 0 0 0 0]",
    )
    _, _, owners, cells, patches = mesh_data(case)
    with pytest.raises(ValueError, match="explicit"):
        scalar_field(case, "40/p", cells, patches)
    _, patch = scalar_field(case, "40/p", cells, patches, pressure_owners=owners)
    assert patch["wing"] == list(range(100, 200))


def test_histories_require_every_equation_and_matching_physical_flux_times(tmp_path):
    case = tmp_path / "case"
    case.mkdir()
    lines = []
    for i in range(1, 41):
        lines.append(f"Time = {i}")
        for name in ("Ux", "Uy", "Uz", "h", "p", "k", "omega"):
            lines.append(
                f"Solving for {name}, Initial residual = {1 if i == 1 else 1e-7}, Final residual = 1e-9"
            )
    (case / "log.rhoSimpleFoam").write_text("\n".join(lines))
    for name in ("netFlux", "absoluteFlux", "forceCoeffs1"):
        (case / "postProcessing" / name / "0").mkdir(parents=True)
    (case / "postProcessing/forceCoeffs1/0/coefficient.dat").write_text(
        "# Time Cd Cl CmPitch\n" + "\n".join(f"{i} .03 .3 -.1" for i in range(1, 41))
    )
    for name, value in [("netFlux", 0.0001), ("absoluteFlux", 20)]:
        (case / "postProcessing" / name / "0/surfaceFieldValue.dat").write_text(
            "\n".join(f"{i} {value}" for i in range(1, 41))
        )
    result = history_evidence(case, 40)
    assert not result["gates"][
        "all_equations"
    ]  # first iteration remains in the full 40-sample tail
    assert result["maximum_tail_mass_imbalance_fraction"] == pytest.approx(
        0.0001 / 9.99995
    )
    p = case / "log.rhoSimpleFoam"
    p.write_text(p.read_text().replace("Solving for omega", "Solving for bogus"))
    with pytest.raises(ValueError, match="active equation"):
        history_evidence(case, 40)


def test_new_cli_commands_exist():
    for command in (
        "qualify-plate",
        "inspect-plate-qualification",
        "native-wing",
        "inspect-native-wing",
        "compare-wing-meshes",
        "inspect-wing-mesh-comparison",
    ):
        result = CliRunner().invoke(app, [command, "--help"])
        assert result.exit_code == 0, result.output


def test_native_wing_replay_relocation_and_falsified_recipe(tmp_path, monkeypatch):
    source = os.environ.get("WHISPER_WING_REPLAY")
    if not source:
        pytest.skip("Set WHISPER_WING_REPLAY to an acquired native OpenCFD campaign.")
    import whisper.qualification.native_wing as service

    def forbidden(*args, **kwargs):
        raise AssertionError("Offline replay must not probe or execute a backend.")

    monkeypatch.setattr(service, "probe", forbidden)
    monkeypatch.setattr(service, "run_process", forbidden)
    expected = inspect_wing(source)
    root = tmp_path / "relocated"
    shutil.copytree(source, root)
    assert inspect_wing(root) == expected
    assert expected["physical_validation"] == "not_assessed"
    p = root / "case/system/snappyHexMeshDict"
    p.write_text(p.read_text().replace("nSurfaceLayers 28", "nSurfaceLayers 99"))
    (root / "receipt.json").unlink()
    seal(root, "native-onera-m6-v1")
    with pytest.raises(ValueError, match="recipe"):
        inspect_wing(root)


def test_native_plate_qualification_decision_replays():
    source = os.environ.get("WHISPER_PLATE_QUALIFICATION")
    if not source:
        pytest.skip("Set WHISPER_PLATE_QUALIFICATION to an eight-case native campaign.")
    result = inspect_plate_qualification(source)
    assert result["physical_validation"] == "not_assessed"
    assert (result["numerical_verification"] == "passed_within_envelope") == all(
        result["gates"].values()
    )


def test_wing_desktop_opens_and_plots_native_evidence(monkeypatch):
    source = os.environ.get("WHISPER_WING_REPLAY")
    if not source:
        pytest.skip("Set WHISPER_WING_REPLAY for native desktop acceptance.")
    import tkinter as tk

    from whisper.workbench.wing_ui import WingPane

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Desktop display required.")
    try:
        pane = WingPane(root, SimpleNamespace(closed=False, running=False))
        pane.pack()
        report = inspect_wing(source)
        pane.show(Path(source), report)
        pane._plot(report)
        root.update()
        assert "Qualification: blocked" in pane.summary.get()
        assert (
            len([w for w in pane.winfo_children() if isinstance(w, tk.Toplevel)]) == 1
        )
    finally:
        root.destroy()


@pytest.mark.parametrize(
    "failure",
    ["reference", "grid", "domain", "run", "drag", "iteration", "no_extra_iterations"],
)
def test_plate_decision_never_promotes_one_failed_gate(tmp_path, monkeypatch, failure):
    import copy

    import whisper.qualification.plate_qualification as service
    from whisper.service import write_json

    names = ["coarse", "medium", "fine", "expanded"]
    study = {
        "execution": "completed",
        "cases": [{"exported_evidence_checks": "passed"} for _ in names],
        "references": {name: {"status": "passed"} for name in names},
        "grid_study": {"exported_study_checks": "passed"},
        "domain_check": {"status": "passed"},
    }
    audit = {
        "cases": [{"drag": {"reconciliation": {"status": "passed"}}} for _ in names]
    }
    comparison = {
        "cases": [
            {"additional_iterations_completed": True, "relative_tail_cd_change": 0.004}
            for _ in names
        ]
    }
    studies = [copy.deepcopy(study), copy.deepcopy(study)]
    audits = [copy.deepcopy(audit), copy.deepcopy(audit)]
    for folder, budget in zip(("baseline", "longer"), service.BUDGETS):
        (tmp_path / folder).mkdir()
        write_json(
            tmp_path / folder / "plan.json",
            PlatePlan(
                mode="study",
                family="wall-focused",
                recipe="pressure-outlet-first-order-sa",
                iterations=budget,
            ).model_dump(),
        )
    monkeypatch.setattr(service, "inspect_plate", lambda p: studies[p.name == "longer"])
    monkeypatch.setattr(service, "analyze_plate", lambda p: audits[p.name == "longer"])
    monkeypatch.setattr(service, "_iteration_check", lambda *args: comparison)
    assert (
        service.assess_plate(tmp_path)["numerical_verification"]
        == "passed_within_envelope"
    )
    if failure == "reference":
        studies[1]["references"]["fine"]["status"] = "failed"
    elif failure == "grid":
        studies[0]["grid_study"]["exported_study_checks"] = "failed"
    elif failure == "domain":
        studies[1]["domain_check"]["status"] = "blocked_by_run_checks"
    elif failure == "run":
        studies[1]["cases"][3]["exported_evidence_checks"] = "failed"
    elif failure == "drag":
        audits[0]["cases"][2]["drag"]["reconciliation"]["status"] = "failed"
    elif failure == "iteration":
        comparison["cases"][2]["relative_tail_cd_change"] = 0.00501
    else:
        comparison["cases"][1]["additional_iterations_completed"] = False
    assert service.assess_plate(tmp_path)["numerical_verification"] == "blocked"


def test_closed_boundary_transport_cannot_hide_in_open_mass_balance(
    tmp_path, monkeypatch
):
    from whisper.qualification import wing_fields

    patches = {
        "wing": ("wall", 0, 1),
        "farfield": ("patch", 1, 2),
        "symmetry": ("symmetryPlane", 3, 0),
    }
    monkeypatch.setattr(
        wing_fields, "mesh_data", lambda _: ([], [[], [], []], [], 1, patches)
    )
    (tmp_path / "40").mkdir()

    def write(closed):
        (tmp_path / "40/phi").write_text(
            foam_file(
                "phi",
                f"dimensions [1 0 -1 0 0 0 0]; internalField nonuniform List<scalar> 0(); boundaryField {{wing {{type calculated; value uniform {closed};}} farfield {{type calculated; value nonuniform List<scalar> 2(-10 10);}} symmetry {{type symmetryPlane;}}}}",
                "surfaceScalarField",
            )
        )

    write(0)
    assert wing_fields.boundary_flux(tmp_path, "40")["passed"]
    write(0.1)
    result = wing_fields.boundary_flux(tmp_path, "40")
    assert result["mass_imbalance_fraction"] == 0 and not result["passed"]


def test_plate_preflight_preserves_source_mirror(tmp_path):
    from whisper.qualification.plate_qualification import qualify_plate

    source = tmp_path / "source"
    source.mkdir()
    solver = tmp_path / "solver"
    solver.touch()
    with pytest.raises(ValueError, match="outside the source mirror"):
        qualify_plate(source / "new-output", solver, sources=source)
    assert list(source.iterdir()) == []


@pytest.mark.parametrize(
    "treatment,expected",
    [
        (
            "wall_resolved",
            "3449358f1094589b9dd1d49d8eb36b148debfd4f94b9523be6e0d8b8690a8ec4",
        ),
        (
            "wall_function",
            "3459eb19d3b5fcee3d5742e6355e963e37db166440b6db3931eeb2e60cb3f86a",
        ),
    ],
)
def test_legacy_wing_dictionary_bytes_retain_027_identity(treatment, expected):
    import hashlib
    import json

    assert (
        hashlib.sha256(
            json.dumps(case_files(wall_treatment=treatment), sort_keys=True).encode()
        ).hexdigest()
        == expected
    )


def test_motion_shrinker_is_explicit_and_supplies_all_native_solver_settings():
    legacy = case_files()
    motion = case_files(layer_shrinker="displacement_laplacian")
    assert {k for k in legacy if legacy[k] != motion[k]} == {
        "system/snappyHexMeshDict",
        "system/fvSchemes",
        "system/fvSolution",
    }
    assert (
        "meshShrinker displacementMotionSolver;" in motion["system/snappyHexMeshDict"]
    )
    assert (
        "diffusivity quadratic inverseDistance 1(wing);"
        in motion["system/snappyHexMeshDict"]
    )
    assert (
        "laplacian(diffusivity,cellDisplacement) Gauss linear corrected;"
        in motion["system/fvSchemes"]
    )
    assert "cellDisplacement {solver GAMG;" in motion["system/fvSolution"]
    assert WingPlan(runtime={"root": "/opt/openfoam"}).layer_shrinker == "medial_axis"
    with pytest.raises(ValueError):
        WingPlan(runtime={"root": "/opt/openfoam"}, layer_shrinker="automatic")
    with pytest.raises(ValueError):
        case_files(layer_shrinker="automatic")


@pytest.fixture
def mesh_pair(tmp_path, monkeypatch, manufactured_wing):
    # Manufactured native wall format + mocked campaign admission, not CFD evidence.
    import copy
    from whisper.qualification import wing_mesh_study as service
    from whisper.qualification.capture import read_json, verify
    from whisper.service import write_json

    case, write = manufactured_wing
    wall = wall_evidence(case)
    assert not wall["passed"]  # mesh-only has no solved y+
    report = {
        "execution": "completed",
        "wall": wall,
        "stages": [
            {"name": n, "status": "completed", "return_code": 0}
            for n in (
                "geometry",
                "blockMesh",
                "surfaceFeatureExtract",
                "snappyHexMesh",
                "checkMesh",
                "checkMesh.full",
            )
        ],
        "gates": {"mesh_quality": True, "extended_mesh_quality": True},
        "numerical_qualification": "blocked",
    }
    roots = [tmp_path / "old", tmp_path / "new"]
    for root, shrinker in zip(roots, ("medial_axis", "displacement_laplacian")):
        root.mkdir()
        (root / "case/constant/triSurface").mkdir(parents=True)
        (root / "geometry.stp").write_text("manufactured fixture")
        (root / "case/constant/triSurface/wing.stl").write_text("manufactured surface")
        write_json(
            root / "plan.json",
            WingPlan(
                runtime={"root": "/opt/openfoam"}, layer_shrinker=shrinker
            ).model_dump(),
        )
        write_json(
            root / "runtime.json", {"identities": {"mesh": "fixture-runtime-digest"}}
        )
        write_json(root / "report.json", copy.deepcopy(report))
        seal(root, "native-onera-m6-v1")

    def admit_fixture(root):
        verify(root, "native-onera-m6-v1")
        return read_json(Path(root) / "report.json")

    monkeypatch.setattr(service, "inspect_wing", admit_fixture)
    return roots


def test_mesh_only_screening_keeps_yplus_flow_and_qualification_separate(
    mesh_pair, tmp_path
):
    from whisper.qualification.wing_mesh_study import (
        compare_wing_meshes,
        inspect_wing_mesh_comparison,
    )

    root = tmp_path / "comparison"
    result = compare_wing_meshes(*mesh_pair, root)
    assert result["candidate"]["mesh_screening"] == "passed"
    assert not result["candidate"]["y_plus_assessed"]
    assert result["numerical_qualification"] == "blocked"
    assert result["physical_validation"] == "not_assessed"
    relocated = tmp_path / "relocated"
    shutil.move(root, relocated)
    for source in mesh_pair:
        shutil.rmtree(source)
    assert inspect_wing_mesh_comparison(relocated) == result


@pytest.mark.parametrize(
    "failure", ["tip", "unsupported", "quality", "execution", "missing"]
)
def test_layer_screening_blocks_each_independent_missing_gate(mesh_pair, failure):
    from whisper.qualification.capture import read_json
    from whisper.qualification.wing_mesh_study import mesh_summary

    report = read_json(mesh_pair[1] / "report.json")
    assert mesh_summary(report)["mesh_screening"] == "passed"
    if failure == "tip":
        report["wall"]["regions"][-1]["layer_area_fraction"] = 0.98
    elif failure == "unsupported":
        report["wall"]["coverage_complete"] = False
        report["wall"]["geometry_issues"] = [{"face_id": 3}]
    elif failure == "quality":
        report["gates"]["extended_mesh_quality"] = False
    elif failure == "execution":
        report["stages"][-1]["status"] = "failed"
    else:
        report["wall"] = None
    assert mesh_summary(report)["mesh_screening"] == "blocked"


@pytest.mark.parametrize(
    "change",
    ["surface_level", "wall_treatment", "layer_shrinker", "runtime", "geometry", "stl"],
)
def test_mesh_comparison_refuses_uncontrolled_changes_before_output(
    mesh_pair, tmp_path, change
):
    from whisper.qualification.capture import read_json
    from whisper.qualification.wing_mesh_study import compare_wing_meshes
    from whisper.service import write_json

    root = mesh_pair[1]
    if change in ("surface_level", "wall_treatment", "layer_shrinker"):
        plan = read_json(root / "plan.json")
        plan[change] = {
            "surface_level": 5,
            "wall_treatment": "wall_function",
            "layer_shrinker": "medial_axis",
        }[change]
        write_json(root / "plan.json", plan)
    elif change == "runtime":
        write_json(root / "runtime.json", {"identities": {"mesh": "changed-runtime"}})
    else:
        (
            root
            / (
                "geometry.stp"
                if change == "geometry"
                else "case/constant/triSurface/wing.stl"
            )
        ).write_text("changed")
    (root / "receipt.json").unlink()
    seal(root, "native-onera-m6-v1")
    output = tmp_path / "must-not-exist"
    with pytest.raises(ValueError):
        compare_wing_meshes(*mesh_pair, output)
    assert not output.exists()


def test_mesh_comparison_rejects_resealed_report_and_source_damage(mesh_pair, tmp_path):
    from whisper.qualification.capture import read_json
    from whisper.qualification.wing_mesh_study import (
        KIND,
        compare_wing_meshes,
        inspect_wing_mesh_comparison,
    )
    from whisper.service import write_json

    root = tmp_path / "comparison"
    compare_wing_meshes(*mesh_pair, root)
    report = read_json(root / "report.json")
    report["numerical_qualification"] = "passed_within_envelope"
    write_json(root / "report.json", report)
    (root / "receipt.json").unlink()
    seal(root, KIND)
    with pytest.raises(ValueError, match="reproduce"):
        inspect_wing_mesh_comparison(root)
    (root / "candidate/geometry.stp").write_text("changed")
    with pytest.raises(ValueError, match="hash"):
        inspect_wing_mesh_comparison(root)


def test_mesh_comparison_cli_and_cancellation_preserve_sources(mesh_pair, tmp_path):
    import json
    import threading
    from whisper.qualification.wing_mesh_study import compare_wing_meshes

    output = tmp_path / "comparison"
    result = CliRunner().invoke(
        app, ["compare-wing-meshes", *map(str, mesh_pair), "--output", str(output)]
    )
    assert result.exit_code == 0, result.output
    replay = CliRunner().invoke(app, ["inspect-wing-mesh-comparison", str(output)])
    assert replay.exit_code == 0 and json.loads(result.output) == json.loads(
        replay.output
    )
    cancel = threading.Event()
    cancel.set()
    with pytest.raises(ValueError, match="cancelled"):
        compare_wing_meshes(*mesh_pair, tmp_path / "cancelled", cancel=cancel)
    assert not (tmp_path / "cancelled").exists()
    with pytest.raises(ValueError, match="outside"):
        compare_wing_meshes(*mesh_pair, mesh_pair[0] / "nested")


def test_mesh_comparison_desktop_controls_and_span_table(
    mesh_pair, monkeypatch, tmp_path
):
    import threading
    import tkinter as tk
    from whisper.qualification.capture import read_json
    from whisper.workbench import wing_ui

    try:
        root = tk.Tk()
    except tk.TclError:
        pytest.skip("Desktop display required for manufactured mesh comparison UI.")
    try:
        owner = SimpleNamespace(
            closed=False,
            running=False,
            cancel=threading.Event(),
            output=lambda _: str(tmp_path / "ui-comparison"),
            task=lambda work, callback: callback(work()),
        )
        pane = wing_ui.WingPane(root, owner)
        pane.pack()
        assert pane.shrinker.get() == "medial_axis" and pane.level.get() == "4"
        pane.shrinker.set("displacement_laplacian")
        pane.show(mesh_pair[1], read_json(mesh_pair[1] / "report.json"))
        assert "Execution: completed" in pane.summary.get()
        assert "Mesh screening: passed" in pane.summary.get()
        assert "Qualification: blocked" in pane.summary.get()
        monkeypatch.setattr(
            wing_ui.filedialog, "askdirectory", lambda **_: str(mesh_pair[0])
        )
        pane.compare()
        root.update()
        windows = [w for w in pane.winfo_children() if isinstance(w, tk.Toplevel)]
        assert len(windows) == 1
        tables = [
            w
            for frame in windows[0].winfo_children()
            for w in frame.winfo_children()
            if isinstance(w, wing_ui.ttk.Treeview)
        ]
        assert len(tables) == 1
        rows = [tables[0].item(i, "values") for i in tables[0].get_children()]
        assert any(row[0].startswith("Span [0.99,") for row in rows)
    finally:
        root.destroy()
