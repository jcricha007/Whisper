"""Explicit OpenCFD ONERA M6 dictionaries; no private meshing or flow numerics."""

import math
from pathlib import Path

from .catalog import BASE

MESH_PROFILES = ("baseline", "motion_min_iter2", "shock_wake", "motion_min_iter2_shock_wake")
SENSITIVITY_PROFILES = ("background_medium", "background_fine", "expanded_domain")

LAYER_PROFILES = ("baseline", "stack40", "buffer2", "stack40_buffer2")
# Separate from the frozen 043 matrix. These controls are opt-in only.
RECOVERY_PROFILES = ("compact20", "strict_quality", "compact20_strict_quality")
# Geometric sum describes the existing requested stack, not a meshing method.
WALL_RESOLVED_STACK_THICKNESS = 1e-6 * (1.3**28 - 1) / (1.3 - 1)

STEP_PATH = "Onerawingnumerics_grids/AileM6_with_sharp_TE.stp"
STEP_URL = BASE + STEP_PATH
STEP_SHA256 = "0ed2862f3952d04b747b0f90e47062d059ff98b2e48933a323d1c6b66771a7bf"
ROOT_CHORD_M = 0.810491484086
REFERENCE_SEMISPAN = 1.47601797621980
FULL_SEMISPAN = 1.218534153 / ROOT_CHORD_M
AREA = 1.15315084119231
MAC = 0.801672958512342
MACH = 0.84
TEMPERATURE = 300.0
REYNOLDS = 14.6e6
R = 287.058
MU = 1.716e-5 * (TEMPERATURE / 273.15) ** 1.5 * (273.15 + 110.4) / (TEMPERATURE + 110.4)
SPEED = MACH * math.sqrt(1.4 * R * TEMPERATURE)
RHO = REYNOLDS * MU / SPEED
PRESSURE = RHO * R * TEMPERATURE
DYNAMIC_PRESSURE = 0.5 * RHO * SPEED**2
ANGLE = math.radians(3.06)
U = (SPEED * math.cos(ANGLE), 0.0, SPEED * math.sin(ANGLE))


def foam_file(name, body, cls="dictionary"):
    return f"FoamFile {{ version 2.0; format ascii; class {cls}; object {Path(name).name}; }}\n{body}\n"


def case_files(
    iterations=1000,
    level=4,
    wall_treatment="wall_resolved",
    layer_shrinker="medial_axis",
    mesh_profile="baseline",
    layer_profile="baseline",
):
    """Frozen numerical recipe; refinement and wall treatment are explicit inputs."""
    if level not in (4, 5, 6) or not 40 <= iterations <= 10000:
        raise ValueError("Unsupported wing budget or surface level.")
    if wall_treatment not in ("wall_resolved", "wall_function"):
        raise ValueError("Unknown wing wall treatment.")
    if layer_shrinker not in ("medial_axis", "displacement_laplacian"):
        raise ValueError("Unknown wing layer shrinker.")
    if mesh_profile not in MESH_PROFILES + SENSITIVITY_PROFILES:
        raise ValueError("Unknown bounded M6 mesh profile.")
    if mesh_profile.startswith("motion_min_iter2") and layer_shrinker != "displacement_laplacian":
        raise ValueError("The motion profile requires displacement_laplacian.")
    if layer_profile not in LAYER_PROFILES + RECOVERY_PROFILES:
        raise ValueError("Unknown bounded M6 layer profile.")
    if layer_profile != "baseline" and wall_treatment != "wall_resolved":
        raise ValueError("Layer profiles require wall_resolved treatment.")
    fields = {}

    def write(name, body, cls="dictionary"):
        fields[name] = foam_file(name, body, cls)

    write(
        "system/blockMeshDict",
        """scale 1;
vertices ((-5 0 -5)(7 0 -5)(7 5 -5)(-5 5 -5)(-5 0 5)(7 0 5)(7 5 5)(-5 5 5));
blocks (hex (0 1 2 3 4 5 6 7) (24 10 20) simpleGrading (1 1 1));
edges (); boundary (
 symmetry {type symmetryPlane; faces ((0 1 5 4));}
 farfield {type patch; faces ((0 4 7 3)(1 2 6 5)(3 7 6 2)(0 3 2 1)(4 5 6 7));}
); mergePatchPairs ();""",
    )
    if mesh_profile in SENSITIVITY_PROFILES:
        # Keep the original recipe byte-identical. The expanded box adds
        # whole 0.5 m cells without shifting any of the original grid planes.
        name = "system/blockMeshDict"
        counts = {"background_medium": "(36 15 30)", "background_fine": "(48 20 40)",
                  "expanded_domain": "(36 16 32)"}
        fields[name] = fields[name].replace("(24 10 20)", counts[mesh_profile])
        if mesh_profile == "expanded_domain":
            fields[name] = fields[name].replace(
                "((-5 0 -5)(7 0 -5)(7 5 -5)(-5 5 -5)(-5 0 5)(7 0 5)(7 5 5)(-5 5 5))",
                "((-8 0 -8)(10 0 -8)(10 8 -8)(-8 8 -8)(-8 0 8)(10 0 8)(10 8 8)(-8 8 8))")
    write(
        "system/surfaceFeatureExtractDict",
        "wing.stl {extractionMethod extractFromSurface; extractFromSurfaceCoeffs {includedAngle 150;} writeObj no;}",
    )
    first = 1e-6 if wall_treatment == "wall_resolved" else 1e-4
    layers = 28 if wall_treatment == "wall_resolved" else 12
    write(
        "system/snappyHexMeshDict",
        f"""castellatedMesh true; snap true; addLayers true;
geometry {{wing.stl {{type triSurfaceMesh; name wing;}}}}
castellatedMeshControls {{
 maxLocalCells 1500000; maxGlobalCells 1500000; minRefinementCells 0; maxLoadUnbalance 0.1; nCellsBetweenLevels 3;
 features ({{file "wing.eMesh"; level {level + 1};}});
 refinementSurfaces {{wing {{level ({level} {level + 1}); patchInfo {{type wall;}}}}}}
 resolveFeatureAngle 30; refinementRegions {{}} locationInMesh (-4 2 1); allowFreeStandingZoneFaces true;
}}
snapControls {{nSmoothPatch 5; tolerance 2; nSolveIter 30; nRelaxIter 5; nFeatureSnapIter 10; implicitFeatureSnap false; explicitFeatureSnap true; multiRegionFeatureSnap false;}}
addLayersControls {{
 relativeSizes false; layers {{wing {{nSurfaceLayers {layers};}}}}
 expansionRatio 1.3; firstLayerThickness {first:.12g}; minThickness {first / 10:.12g};
 nGrow 0; featureAngle 130; slipFeatureAngle 30; nRelaxIter 5; nSmoothSurfaceNormals 3; nSmoothNormals 3; nSmoothThickness 10;
 maxFaceThicknessRatio 0.5; maxThicknessToMedialRatio 0.3; minMedialAxisAngle 90; nMedialAxisIter 10; nBufferCellsNoExtrude 0; nLayerIter 50; nRelaxedIter 20;
}}
meshQualityControls {{
 maxNonOrtho 65; maxBoundarySkewness 20; maxInternalSkewness 4; maxConcave 80;
 minVol 1e-18; minTetQuality 1e-30; minArea -1; minTwist 0.02; minDeterminant 1e-8;
 minFaceWeight 0.01; minVolRatio 0.01; minTriangleTwist -1; nSmoothScale 4; errorReduction 0.75;
}}
writeFlags (layerSets layerFields); debug 0; mergeTolerance 1e-9;""",
    )
    if layer_profile in RECOVERY_PROFILES:
        name = "system/snappyHexMeshDict"
        if layer_profile.startswith("compact20"):
            fields[name] = fields[name].replace("nSurfaceLayers 28;", "nSurfaceLayers 20;")
        if layer_profile.endswith("strict_quality"):
            # Align the generator with the downstream full checkMesh thresholds.
            fields[name] = fields[name].replace("minDeterminant 1e-8;", "minDeterminant 0.001;")
            fields[name] = fields[name].replace("minFaceWeight 0.01;", "minFaceWeight 0.05;")
    if layer_profile.startswith("stack40"):
        # OpenCFD firstAndOverall computes growth itself from first cell,
        # total requested thickness and count. No private mesh numerics.
        name = "system/snappyHexMeshDict"
        fields[name] = fields[name].replace("nSurfaceLayers 28;", "nSurfaceLayers 40;")
        fields[name] = fields[name].replace(
            "expansionRatio 1.3; firstLayerThickness 1e-06;",
            "thicknessModel firstAndOverall; firstLayerThickness 1e-06; "
            f"thickness {WALL_RESOLVED_STACK_THICKNESS:.17g};",
        )
    if layer_profile.endswith("buffer2"):
        name = "system/snappyHexMeshDict"
        fields[name] = fields[name].replace("nBufferCellsNoExtrude 0;", "nBufferCellsNoExtrude 2;")
    funcs = f"""forceCoeffs1 {{type forceCoeffs; libs ("libforces.so"); writeControl timeStep; writeInterval 1;
 patches (wing); rho rho; rhoInf {RHO:.17g}; CofR (0 0 0);
 liftDir ({-math.sin(ANGLE):.17g} 0 {math.cos(ANGLE):.17g}); dragDir ({math.cos(ANGLE):.17g} 0 {math.sin(ANGLE):.17g}); pitchAxis (0 1 0);
 magUInf {SPEED:.17g}; lRef {MAC:.17g}; Aref {AREA:.17g}; pInf {PRESSURE:.17g};}}
 yPlus {{type yPlus; libs ("libfieldFunctionObjects.so"); writeControl writeTime;}}
 centres {{type writeCellCentres; libs ("libfieldFunctionObjects.so"); writeControl writeTime;}}
"""
    for name, operation in [("netFlux", "sum"), ("absoluteFlux", "sumMag")]:
        funcs += f'{name} {{type surfaceFieldValue; libs ("libfieldFunctionObjects.so"); regionType patch; name farfield; operation {operation}; fields (phi); writeFields false; writeControl timeStep; writeInterval 1;}}\n'
    write(
        "system/controlDict",
        f"""application rhoSimpleFoam; startFrom startTime; startTime 0; stopAt endTime; endTime {iterations}; deltaT 1;
writeControl timeStep; writeInterval {iterations}; purgeWrite 0; writeFormat ascii; writePrecision 12; writeCompression off;
timeFormat general; timePrecision 8; runTimeModifiable false;
functions {{{funcs}}}""",
    )
    write(
        "constant/thermophysicalProperties",
        f"""thermoType {{type hePsiThermo; mixture pureMixture; transport sutherland; thermo hConst; equationOfState perfectGas; specie specie; energy sensibleEnthalpy;}}
mixture {{specie {{molWeight {8314.46261815324 / R:.17g};}}
 thermodynamics {{Cp {3.5 * R:.17g}; Hf 0;}}
 transport {{As {1.716e-5 * (273.15 + 110.4) / 273.15**1.5:.17g}; Ts 110.4;}}}}""",
    )
    write(
        "constant/turbulenceProperties",
        "simulationType RAS; RAS {RASModel kOmegaSST; turbulence on; printCoeffs on;}",
    )
    write(
        "system/fvSchemes",
        """ddtSchemes {default steadyState;}
gradSchemes {default cellLimited Gauss linear 1;}
divSchemes {default none; div(phid,p) Gauss upwind; div(phi,U) bounded Gauss linearUpwindV grad(U); div(phi,h) bounded Gauss linearUpwind grad(h); div(phi,K) bounded Gauss upwind; div(phi,k) bounded Gauss upwind; div(phi,omega) bounded Gauss upwind; div(((rho*nuEff)*dev2(T(grad(U))))) Gauss linear;}
laplacianSchemes {default Gauss linear limited 0.5;}
interpolationSchemes {default linear;}
snGradSchemes {default limited 0.5;}
wallDist {method meshWave;}
fluxRequired {default no; p;}
""",
    )
    write(
        "system/fvSolution",
        """solvers {
 p {solver GAMG; smoother GaussSeidel; tolerance 1e-8; relTol 0.01;}
 "(U|h|k|omega)" {solver smoothSolver; smoother symGaussSeidel; tolerance 1e-8; relTol 0.05;}
}
SIMPLE {nNonOrthogonalCorrectors 1; consistent yes; transonic yes; pMinFactor 0.1; pMaxFactor 3;}
relaxationFactors {fields {p 0.2; rho 0.1;} equations {U 0.5; h 0.5; k 0.5; omega 0.5;}}
""",
    )
    k = 1.5 * (0.001 * SPEED) ** 2
    omega = RHO * k / (3 * MU)  # explicitly fixed 0.1% intensity, nu_t/nu=3
    values = {
        "U": (
            "volVectorField",
            "[0 1 -1 0 0 0 0]",
            "(" + " ".join(format(v, ".17g") for v in U) + ")",
            "fixedValue",
            "(0 0 0)",
        ),
        "p": (
            "volScalarField",
            "[1 -1 -2 0 0 0 0]",
            format(PRESSURE, ".17g"),
            "zeroGradient",
            None,
        ),
        "T": ("volScalarField", "[0 0 0 1 0 0 0]", "300", "zeroGradient", None),
        "k": (
            "volScalarField",
            "[0 2 -2 0 0 0 0]",
            format(k, ".17g"),
            "kqRWallFunction" if wall_treatment == "wall_function" else "fixedValue",
            "1e-12",
        ),
        "omega": (
            "volScalarField",
            "[0 0 -1 0 0 0 0]",
            format(omega, ".17g"),
            "omegaWallFunction",
            format(omega, ".17g"),
        ),
        "nut": (
            "volScalarField",
            "[0 2 -1 0 0 0 0]",
            "0",
            "nutkWallFunction"
            if wall_treatment == "wall_function"
            else "nutLowReWallFunction",
            "0",
        ),
        "alphat": (
            "volScalarField",
            "[1 -1 -1 0 0 0 0]",
            "0",
            "compressible::alphatWallFunction",
            "0",
        ),
    }
    for name, (cls, dim, value, wall, wval) in values.items():
        if name == "U":
            far = f"type freestreamVelocity; freestreamValue uniform {value}; value uniform {value};"
        elif name == "p":
            far = f"type freestreamPressure; freestreamValue uniform {value}; value uniform {value};"
        elif name in ("T", "k", "omega"):
            far = f"type freestream; freestreamValue uniform {value}; value uniform {value};"
        else:
            far = f"type calculated; value uniform {value};"
        walltext = f"type {wall};" + (
            f" value uniform {wval};" if wval is not None else ""
        )
        write(
            "0/" + name,
            f"dimensions {dim}; internalField uniform {value}; boundaryField {{symmetry {{type symmetryPlane;}} farfield {{{far}}} wing {{{walltext}}}}}",
            cls,
        )
    if layer_shrinker == "displacement_laplacian":
        # OpenCFD's external motion solver owns the mesh displacement. Keep the
        # legacy default byte-identical so previously sealed captures replay.
        name = "system/snappyHexMeshDict"
        fields[name] = fields[name].replace(
            "addLayersControls {\n",
            "addLayersControls {\nmeshShrinker displacementMotionSolver;\n"
            "solver displacementLaplacian;\n"
            "displacementLaplacianCoeffs {diffusivity quadratic inverseDistance 1(wing);}\n",
        )
        name = "system/fvSolution"
        fields[name] = fields[name].replace(
            "solvers {\n",
            "solvers {\ncellDisplacement {solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.01;}\n",
        )
        name = "system/fvSchemes"
        fields[name] = fields[name].replace(
            "laplacianSchemes {",
            "laplacianSchemes {laplacian(diffusivity,cellDisplacement) Gauss linear corrected; ",
        )
    if mesh_profile.startswith("motion_min_iter2"):
        # Installed OpenCFD v2606 annotated snappyHexMeshDict recommends
        # minIter > 1 for cellDisplacement accuracy at points. Keep the same
        # residual tolerances, layer thicknesses, growth and quality criteria.
        name = "system/fvSolution"
        fields[name] = fields[name].replace(
            "cellDisplacement {solver GAMG;",
            "cellDisplacement {minIter 2; solver GAMG;",
        )
    if mesh_profile.endswith("shock_wake"):
        # A priori boxes in the already normalized M6 coordinates. These are
        # candidate refinement regions, not measured shocks or adaptation.
        name = "system/snappyHexMeshDict"
        fields[name] = fields[name].replace(
            "geometry {wing.stl {type triSurfaceMesh; name wing;}}",
            "geometry {wing.stl {type triSurfaceMesh; name wing;}\n"
            " shockEnvelope {type searchableBox; min (0.15 0 -0.2); max (1.55 1.65 0.2);}\n"
            " wakeEnvelope {type searchableBox; min (0.8 0 -0.25); max (3 1.65 0.4);}\n}",
        ).replace(
            "refinementRegions {}",
            "refinementRegions {\n"
            " shockEnvelope {mode inside; levels ((1 4));}\n"
            " wakeEnvelope {mode inside; levels ((1 3));}\n}",
        )
    return fields
