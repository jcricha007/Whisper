"""Face-count evidence from OpenCFD's native nSurfaceLayers field.

The final snappy table's [%] is a thickness ratio, not face coverage. Never
use it to admit a mesh. This intentionally accepts only explicit ASCII data.
"""
from __future__ import annotations

import math
from pathlib import Path
import re
import shutil

BASIS = 'native_nSurfaceLayers_face_counts'


def _text(path):
    path = Path(path)
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 512 * 1024**2:
        raise ValueError('Layer evidence must be a regular bounded ASCII file.')
    text = path.read_text(encoding='ascii')
    text = re.sub(r'/\*.*?\*/|//[^\n]*', '', text, flags=re.S)
    if '#' in text or not re.search(r'\bformat\s+ascii\s*;', text):
        raise ValueError('Explicit ASCII layer evidence required; includes are unsupported.')
    return text


def _patches(text):
    result = {}
    for name, body in re.findall(r'([A-Za-z_][A-Za-z0-9_]*)\s*\{([^{}]*)\}', text):
        if name in result:
            raise ValueError('Duplicate patch in layer evidence.')
        result[name] = body
    return result


def _histogram(body, count):
    if len(re.findall(r'\bvalue\s+', body)) != 1:
        raise ValueError('Exactly one explicit native patch value is required.')
    uniform = re.search(r'\bvalue\s+uniform\s+([^;]+);', body)
    if uniform:
        values = iter([uniform[1]])
    else:
        nonuniform = re.search(r'\bvalue\s+nonuniform\s+List<scalar>\s+(\d+)\s*\(([^()]*)\)\s*;', body)
        if not nonuniform or int(nonuniform[1]) != count:
            raise ValueError('Layer field count differs from native boundary face count.')
        values = (match[0] for match in re.finditer(r'\S+', nonuniform[2]))
    histogram = {}
    seen = 0
    for token in values:
        value = float(token)
        if not math.isfinite(value) or value < 0 or not value.is_integer():
            raise ValueError('Native layer counts must be finite nonnegative integers.')
        seen += 1
        key = str(int(value))
        histogram[key] = histogram.get(key, 0) + (count if uniform else 1)
    if not uniform and seen != count:
        raise ValueError('Layer field count differs from native boundary face count.')
    return histogram


def read_layer_coverage(root):
    """Read captured serial or decomposed fields; missing data never means pass."""
    root = Path(root)
    if root.is_symlink():
        raise ValueError('Layer evidence roots cannot be links.')
    roots = sorted(p for p in root.glob('processor*') if re.fullmatch(r'processor\d+', p.name))
    if not roots:
        roots = [root]
    totals = {}
    for part in roots:
        if part.is_symlink():
            raise ValueError('Layer evidence partitions cannot be links.')
        boundary = _patches(_text(part / 'constant/polyMesh/boundary'))
        fields = _patches(_text(part / '0/nSurfaceLayers'))
        for name, patch in boundary.items():
            if not re.search(r'\btype\s+wall\s*;', patch):
                continue
            match = re.search(r'\bnFaces\s+(\d+)\s*;', patch)
            if not match or name not in fields:
                raise ValueError('Missing native wall patch layer evidence: ' + name)
            count = int(match[1])
            histogram = _histogram(fields[name], count)
            row = totals.setdefault(name, {'faces': 0, 'covered_faces': 0, 'layer_sum': 0, 'histogram': {}})
            row['faces'] += count
            row['covered_faces'] += sum(n for v, n in histogram.items() if int(v) > 0)
            row['layer_sum'] += sum(int(v) * n for v, n in histogram.items())
            for key, n in histogram.items():
                row['histogram'][key] = row['histogram'].get(key, 0) + n
    if not totals or not any(row['faces'] for row in totals.values()):
        raise ValueError('Native layer evidence has no wall faces.')
    for row in totals.values():
        n = row['faces']
        row.update(coverage_basis=BASIS, coverage_pct=100 * row['covered_faces'] / n if n else 0,
                   layers=row.pop('layer_sum') / n if n else 0)
    return totals


def capture_layer_evidence(case):
    """Preserve fields before stock remeshing/decomposition removes them."""
    case = Path(case)
    target = case / 'whisper-layer-evidence'
    if target.exists():
        raise ValueError('Native layer capture already exists.')
    parts = sorted(p for p in case.glob('processor*') if re.fullmatch(r'processor\d+', p.name)) or [case]
    target.mkdir()
    for part in parts:
        dest = target if part == case else target / part.name
        for name in ('0/nSurfaceLayers', 'constant/polyMesh/boundary'):
            source = part / name
            _text(source)
            (dest / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest / name)
    return read_layer_coverage(target)


def measured_layers_pass(layers):
    model = (layers or {}).get('model') or {}
    return (model.get('coverage_basis') == BASIS and model.get('faces', 0) > 0
            and model.get('coverage_pct', 0) >= 70 and model.get('layers', 0) > 0)


def ensure_layer_fields(case):
    """Adapt owned dictionaries, leaving the pinned upstream source unchanged."""
    path = Path(case) / 'system/snappyHexMeshDict'
    text = path.read_text()
    match = re.search(r'\bwriteFlags\s*\(([^()]*)\)\s*;', text)
    if not match:
        raise ValueError('Owned snappy dictionary must declare writeFlags.')
    flags = match[1].split()
    if 'layerFields' not in flags:
        flags.append('layerFields')
    path.write_text(text[:match.start()] + 'writeFlags\n(\n    ' + '\n    '.join(flags) + '\n);' + text[match.end():])
