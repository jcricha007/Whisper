"""Point probes and streamlines inside the isolated pvpython worker.

Coordinates, radius and integration length use the source mesh's units. No
physics, vector reconstruction, or cell-to-point conversion is inferred.
"""
from __future__ import annotations

import math


def _xyz(value, name):
    if len(value) != 3:
        raise ValueError(f'{name} requires three finite coordinates')
    result = [float(v) for v in value]
    if not all(math.isfinite(v) for v in result):
        raise ValueError(f'{name} requires three finite coordinates')
    return result


def _time(reader, time):
    value = float(time)
    if not math.isfinite(value):
        raise ValueError('Time must be finite')
    times = list(getattr(reader, 'TimestepValues', []))
    if times and value not in times:
        raise ValueError('Select an available dataset time')
    reader.UpdatePipeline(value)
    return value


def sample_point(pv, reader, xyz, time=0.0, *, association='POINTS', field=None):
    """Probe one association, retaining mask validity instead of reporting zeros.

    Returns ``{position, time, association, valid, values}``; values maps names
    to lists of native components. ``field=None`` selects all arrays in the
    requested association. Point arrays are interpolated; cell arrays are sampled
    from the containing cell. Duplicate point/cell names remain unambiguous.
    """
    position = _xyz(xyz, 'Probe position')
    if association not in ('POINTS', 'CELLS'):
        raise ValueError('Choose POINTS or CELLS for the probe association')
    time = _time(reader, time)
    arrays = reader.PointData if association == 'POINTS' else reader.CellData
    names = list(arrays.keys()) if field is None else [field]
    if not names or any(name not in arrays.keys() for name in names):
        raise ValueError('Requested probe field is unavailable in this association')
    selected = probe = None
    try:
        selected = pv.PassArrays(Input=reader)
        selected.PointDataArrays = names if association == 'POINTS' else []
        selected.CellDataArrays = names if association == 'CELLS' else []
        selected.FieldDataArrays = []
        probe = pv.ProbeLocation(Input=selected)
        probe.ProbeType.Center = position
        probe.ProbeType.Radius = 0.0
        probe.ProbeType.NumberOfPoints = 1
        probe.UpdatePipeline(time)
        from paraview import servermanager
        sampled = servermanager.Fetch(probe)
        data = sampled.GetPointData()
        mask = data.GetArray('vtkValidPointMask')
        if sampled.GetNumberOfPoints() != 1 or mask is None:
            raise ValueError('ParaView did not return a single probe validity mask')
        valid = bool(mask.GetTuple1(0))
        values = {}
        if valid:
            for name in names:
                array = data.GetArray(name)
                if array is None:
                    raise ValueError(f'Probe did not return numeric field {name}')
                value = list(array.GetTuple(0))
                if not all(math.isfinite(v) for v in value):
                    raise ValueError(f'Probe field {name} contains nonfinite values')
                values[name] = value
        return dict(position=position, time=time, association=association, valid=valid, values=values)
    finally:
        if probe is not None:
            pv.Delete(probe)
        if selected is not None:
            pv.Delete(selected)


def create_streamlines(pv, reader, field, center, radius, length, time=0.0):
    """Create a tracer for an explicit point-associated 3-component vector.

    The returned proxy belongs to the caller, which must delete it when replacing
    the pipeline. Forty-eight seed points, both integration directions, and at
    most 2,000 integration steps provide a bounded interactive starting point.
    """
    center = _xyz(center, 'Seed center')
    radius, length = float(radius), float(length)
    if not all(math.isfinite(v) and v > 0 for v in (radius, length)):
        raise ValueError('Seed radius and streamline length must be positive finite mesh-unit values')
    time = _time(reader, time)
    if field not in reader.PointData.keys() or reader.PointData[field].GetNumberOfComponents() != 3:
        raise ValueError('Streamlines require an explicit point-associated three-component vector')
    tracer = None
    try:
        tracer = pv.StreamTracer(Input=reader)
        tracer.Vectors = ['POINTS', field]
        tracer.SeedType = 'Point Cloud'
        tracer.SeedType.Center = center
        tracer.SeedType.Radius = radius
        tracer.SeedType.NumberOfPoints = 48
        tracer.IntegrationDirection = 'BOTH'
        tracer.MaximumStreamlineLength = length
        tracer.MaximumSteps = 2000
        tracer.UpdatePipeline(time)
        if tracer.GetDataInformation().GetNumberOfPoints() == 0:
            raise ValueError('No streamlines were produced; check seed placement and vector values')
        return tracer
    except Exception:
        if tracer is not None:
            pv.Delete(tracer)
        raise
