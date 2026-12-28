"""Attribute native determinant labels by adjacency on the pinned mixed M6 mesh only."""
import numpy as np

from whisper.qualification.mesh_stream import MeshSources
from whisper.qualification.openfoam_walls import _entry


def _labels(tokens, count, cells):
    # Only these two list lengths can exceed the general integer bound.
    # Require the exact face counts derived from the pinned mesh. Cell labels
    # still go through the normal bounded reader.
    tokens.expect(str(count))
    tokens.expect("(")
    labels = np.fromiter((tokens.integer() for _ in range(count)), dtype=np.int64, count=count)
    tokens.expect(")")
    tokens.done()
    if np.any(labels >= cells):
        raise ValueError("Cell label outside the joined mesh.")
    return labels


def connectivity(case, expected):
    cells = expected["total_cells"]
    patches = expected["boundary_faces"]
    boundary = sum(patches.values())
    incidence = 5 * expected["prisms"] + 4 * expected["tetrahedra"]
    internal, remainder = divmod(incidence - boundary, 2)
    if remainder or internal <= 0:
        raise ValueError("Inconsistent joined face inventory.")
    with MeshSources(case) as sources:
        owners = _labels(sources.tokens("owner", "labelList"), internal + boundary, cells)
        neighbours = _labels(sources.tokens("neighbour", "labelList"), internal, cells)
        tokens = sources.tokens("boundary", "polyBoundaryMesh")
        tokens.expect(str(len(patches)))
        tokens.expect("(")
        start = internal
        seen = set()
        wall = None
        for _ in patches:
            name = tokens.pop()
            data = tokens.dictionary()
            if (name in seen or name not in patches or _entry(data, "startFace") != str(start)
                    or _entry(data, "nFaces") != str(patches[name])):
                raise ValueError("Joined boundary differs from the pinned patch inventory.")
            seen.add(name)
            if name == "wing":
                wall = owners[start:start + patches[name]]
            start += patches[name]
        tokens.expect(")")
        tokens.done()
        sources.verify()
    if wall is None:
        raise ValueError("Missing wing patch.")
    return owners, neighbours, wall


def partition(owners, neighbours, wall, failed, expected):
    """Walk out from the wing without assuming Gmsh or OpenFOAM cell ordering."""
    cells, depth = expected["total_cells"], expected["prism_layers"]
    a, b = owners[:len(neighbours)], neighbours
    degree = np.bincount(owners, minlength=cells) + np.bincount(b, minlength=cells)
    if (np.any(a == b) or np.count_nonzero(degree == 5) != expected["prisms"]
            or np.count_nonzero(degree == 4) != expected["tetrahedra"]
            or np.unique(wall).size != expected["wall"]["faces"] or np.any(degree[wall] != 5)):
        raise ValueError("Inconsistent prism, tetrahedron or wall incidence.")
    # In this conformal extrusion side neighbours are in the same row.
    # Each prism must have exactly one outward connection, ending at a tet.
    row = np.full(cells, -1, dtype=np.int16)
    row[wall] = 0
    for i in range(depth):
        left = (row[a] == i) & (row[b] < 0)
        right = (row[b] == i) & (row[a] < 0)
        source = np.concatenate((a[left], b[right]))
        target = np.concatenate((b[left], a[right]))
        last = i == depth - 1
        if (len(source) != len(wall) or np.unique(source).size != len(wall)
                or np.any(degree[target] != (4 if last else 5))
                or (not last and np.unique(target).size != len(wall))):
            raise ValueError("Missing or branched outward connection in row " + str(i + 1))
        if not last:
            row[target] = i + 1
    if np.any((row >= 0) != (degree == 5)):
        raise ValueError("Unaccounted prism cells.")
    labels = np.fromiter(failed, dtype=np.int64)
    histogram = np.bincount(row[labels] + 1, minlength=depth + 1)
    return dict(tets_below=int(histogram[0]), prisms_below=int(histogram[1:].sum()),
                prisms_below_by_layer=histogram[1:].tolist())


def compare(case, expected, failed):
    observed = partition(*connectivity(case, expected), failed, expected)
    predicted = expected["determinant_estimate"]
    return dict(native_partition=observed, predicted_partition={k: predicted[k] for k in observed},
                partition_matches=all(v == predicted[k] for k, v in observed.items()))
