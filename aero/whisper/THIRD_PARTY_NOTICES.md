# External dependencies and source attribution

Whisper remains original Project Oxcart code under the repository's existing
license. `whisper.workbench` adapts original CFD and plotting code from
`software/prism/src/prism` at `aa6d354e8e8cdb42377cad3969becefb7a03159f`, with
regression coverage from that tree and `software/python-tools/tests`.
The source mapping and exclusions are in `docs/REPOSITORY_AERO_AUDIT.md`.
No external solver or mesher implementation has been copied into Whisper.

| Component | Role | Upstream license/authority |
|---|---|---|
| Python, Tk/Tcl | Runtime and desktop | Python PSF and Tk/Tcl notices from the installed runtime |
| Pydantic | Canonical contracts | MIT |
| Typer | CLI | MIT |
| NumPy | Workbench arrays/statistics | BSD-3-Clause and bundled dependency notices |
| SciPy | Workbench scientific dependencies | BSD-3-Clause and bundled dependency notices |
| Matplotlib | Plots/interactive charts | Matplotlib license agreement and bundled notices |
| PyYAML | Supplied reference/setup reading | MIT |
| Gmsh | External CAD and mesh generation/viewing | GPLv2+; installed by the user, not bundled |
| SU2 | External CFD solution | LGPL-2.1-or-later; installed by the user, not bundled |
| pytest | Development checks | MIT |
| pyGCS 1.1.1 | Optional external grid-convergence analysis | Upstream MIT notice; installed separately, not vendored; review exact distribution notice before redistribution |
| NeuralFoil 0.3.3 | Optional external section evaluation and learned model resources | MIT; installed separately, not vendored |
| AeroSandbox | Optional NeuralFoil geometry parser/fitting dependency | MIT; installed separately |

The optional `tier1-neuralfoil` extra also installs upstream scientific
dependencies including CasADi (LGPL-3.0-or-later), pandas (BSD-3-Clause), dill
(BSD-3-Clause), sortedcontainers (Apache-2.0), tqdm (MPL-2.0 AND MIT) and existing
NumPy/SciPy/Matplotlib/Seaborn dependencies. This list is not a binary-release
license manifest; review notices from the exact resolved distributions before
redistribution. The example NACA0012 coordinates were generated with
AeroSandbox 4.2.10's built-in geometry utility; no upstream numerical source was
copied. NeuralFoil API and MIT license sources:
https://github.com/peterdsharpe/NeuralFoil and its `LICENSE.txt`.

Runtime metadata checked for the development environment: Pydantic 2.14.1,
Typer 0.27.3, NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8, PyYAML 6.0.3,
Gmsh 4.15.2, pytest 8.4.2. These are tested versions, not a promise that every
version in the package ranges is qualified. The actual external SU2 startup
checks used the official 8.5.0 Linux OpenMP release.

The repository is proprietary. Before publishing or distributing a combined
binary/release, review compatibility, source/notice obligations and every
transitive dependency, including Gmsh's distribution conditions. This release
adds source plus optional installation requirements; it is not a public
binary distribution or a license compatibility determination.

Primary sources:

- https://gmsh.info/doc/texinfo/ (API, copying conditions and license)
- https://github.com/su2code/SU2/tree/v8.5.0 (source/license/configuration authority)
- License/notice files accompanying each installed Python distribution

NeuralFoil screening was executed with NeuralFoil 0.3.3 and AeroSandbox 4.2.10.
Raw arrays, versions and selected source/model-resource hashes are recorded in
each screening folder. Confidence does not qualify physical accuracy.

AeroSandbox's separate screening adapter and NFoil retain candidate/probe roles.
Proprietary ANSYS or other comparison tools are not runtime, test or
build dependencies.

## Slipstream component in 0.10.0

The user requested the actual upstream application as close to 1:1 as possible.
MIT-licensed source from https://github.com/OwenTWebb/slipstream at commit
`11a127cfa138ca7a73b39753df79719809ca4c9b` is retained under
`src/whisper/_vendor/slipstream`. Its LICENSE remains intact; SNAPSHOT.json
records SHA-256 identities for stock sources, examples, upstream validation notes
and built UI. WHISPER integration code lives outside the snapshot. The MIT
backend is orchestration/postprocessing, not a bundled OpenFOAM implementation.

Frontend notices are in `_vendor/slipstream/ui-licenses`: React, React DOM,
Scheduler and Three.js (MIT), Chakra Petch and IBM Plex Mono (SIL OFL 1.1).
The upstream lockfile is retained. Node, npm, TypeScript, Vite and Vitest are
development tools; node_modules is excluded from the wheel. Prebuilt assets
permit standalone use without Node.

Optional engine dependencies: FastAPI, Starlette, Uvicorn and python-multipart
(BSD/MIT licenses per installed notices), Trimesh (MIT), Meshio (MIT),
scikit-image (BSD-3-Clause), fast-simplification (MIT and bundled notices),
NumPy and SciPy (BSD-3-Clause plus bundled notices). Transitive packages retain
their installed notices; pip installs them, rather than this source tree
redistributing their wheels. Optional PyMeshLab and macOS packaging assets are
not distributed or required.

OpenCFD OpenFOAM and MPI are separately installed programs, absent from the
wheel. The tested OpenCFD v2606 distributor packages are labelled
`2606.0~rc2-1`; the setup script verifies their SHA-256 checksums. OpenFOAM is
GPLv3. The recipe installs upstream packages through the system package manager;
it does not relicense them. Runtime identities and the unqualified model state
are retained in owned-run receipts.

## Qualification components in 0.11.0

pyGCS 1.1.1 is an optional separately installed external component from
https://pypi.org/project/pyGCS/1.1.1/ and
https://github.com/tomrobin-teschner/pyGCS. No numerical source is vendored or
modified. Its upstream MIT text contains placeholder copyright-holder/year
fields; preserve the installed notice and resolve distribution rights before a
combined binary release. This optional source integration is not a legal
compatibility determination. The adapter records version and source hashes,
normalizing only CRLF for cross-platform identification. NumPy is explicit
because pyGCS's package metadata does not declare its runtime import dependency.

Turbulence Modeling Resource reference assets are fetched only by an explicit
capture action from https://github.com/TMBWG/turbmodels at a pinned commit and
verified SHA-256. They are not bundled in the wheel. Retain source and individual
data provenance, including the ONERA experiment/geometry distinction; review
data-specific redistribution terms before publishing captured assets. Catalog
metadata and exporter contracts do not certify benchmark data licensing.

## Optional SALOME / SMESH job bridge

SALOME GEOM, SMESH, NETGENPLUGIN and NETGEN are external, separately installed
open-source components. Their upstream repositories publish LGPL-2.1 notices:
https://github.com/SalomePlatform/geom,
https://github.com/SalomePlatform/smesh/blob/master/COPYING,
https://github.com/SalomePlatform/netgenplugin/blob/master/LICENSE and
https://github.com/NGSolve/netgen/blob/master/LICENSE.

WHISPER exports its own Python orchestration script calling their public APIs;
it does not vendor upstream source, distribute their binaries or require
proprietary MeshGems plugins. Retain all distributor notices when installing
SALOME. Redistribution of a combined runtime requires a separate dependency
and license audit. See docs/SALOME_SMESH_WORKFLOW.md for adoption limits and
native acceptance requirements.

