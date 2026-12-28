"""Parameter studies made from the same configuration as the 3D case editor.

Preparation never starts a solver. Each explicit run creates a fresh saved case
and uses the ordinary owned runner, including its admission and cleanup rules.
"""
from __future__ import annotations

import csv
import hashlib
import itertools
import math
import shutil
import tempfile
from pathlib import Path

from whisper.qualification.capture import check_cancel, digest, local, read_json
from whisper.service import write_json
from .cfd_run3d import build_run3d_case, validate_reference_inputs
from .cfd_run_stop import RunStopOptions, config_with_stopping

MAX_POINTS = 1000
FORMAT = 'whisper-parameter-study'
STUDY_DEFAULTS = dict(mode='Single case', speed='', alpha='', beta='', seconds='86400', path='')


def build_case(mesh, snapshot, overrides=None):
    """Preserve all active case settings; change only the requested sweep axes."""
    inputs = snapshot['inputs'] | (overrides or {})
    validate_reference_inputs(inputs)
    config, audit = build_run3d_case(Path(mesh), inputs, **snapshot['options'])
    stopping = snapshot['stopping']
    RunStopOptions.from_values(stopping, inputs)
    config = config_with_stopping(config, stopping)
    audit['run_stopping'] = stopping
    audit['config_sha256'] = hashlib.sha256(config.encode('utf-8')).hexdigest()
    return config, audit


def parse_axis(text, *, name, positive=False):
    try:
        values = [float(value.strip()) for value in text.split(',')]
    except (ValueError, AttributeError) as exc:
        raise ValueError(f'{name}: enter comma-separated numbers.') from exc
    if (not values or len(values) > MAX_POINTS or len(values) != len(set(values))
            or any(not math.isfinite(v) or (v <= 0 if positive else not -90 <= v <= 90) for v in values)):
        raise ValueError(f'{name}: use unique, finite ' + ('positive values.' if positive else 'angles from -90 to 90 degrees.'))
    return values


def matrix(snapshot, speed, alpha, beta):
    key = 'INC_SPEED' if snapshot['inputs']['SOLVER'] == 'INC_RANS' else 'MACH_NUMBER'
    axes = (parse_axis(speed, name='Speed' if key == 'INC_SPEED' else 'Mach', positive=True),
            parse_axis(alpha, name='Angle of attack'), parse_axis(beta, name='Sideslip'))
    count = math.prod(map(len, axes))
    if count > MAX_POINTS:
        raise ValueError(f'This study has {count:,} points; use at most {MAX_POINTS:,}.')
    return [dict(zip((key, 'AOA', 'SIDESLIP_ANGLE'), map(str, point))) for point in itertools.product(*axes)]


def owned_run_issue(config):
    """Explain the existing Windows profile without substituting simpler physics."""
    from whisper.legacy_capsule import strict_assignments, _validate_options
    try:
        _validate_options(strict_assignments(config.encode('utf-8')))
    except ValueError as exc:
        return str(exc)
    return ''


def prepare_study(mesh, snapshot, speed, alpha, beta, output, *, timeout_seconds=86400, cancel=None):
    points = matrix(snapshot, speed, alpha, beta)
    if (type(timeout_seconds) is not int or not 1 <= timeout_seconds <= 604800):
        raise ValueError('Wall time per point must be 1–604800 seconds.')
    target = Path(output).absolute()
    local(target.parent, target.name)
    if target.exists():
        raise FileExistsError('Choose a new study folder.')
    check_cancel(cancel)
    # Only one mesh copy is stored in the study, regardless of matrix size.
    with tempfile.TemporaryDirectory(prefix='.whisper-study-', dir=target.parent) as temporary:
        staging = Path(temporary) / 'capture'
        staging.mkdir()
        original_pin = digest(Path(mesh))
        shutil.copyfile(mesh, staging / 'mesh.su2')
        if digest(staging / 'mesh.su2') != original_pin:
            raise ValueError('Mesh changed while preparing the study.')
        records = []
        for index, values in enumerate(points):
            check_cancel(cancel)
            name = f'point-{index:04d}'
            config, audit = build_case(staging / 'mesh.su2', snapshot, values)
            audit['mesh']['path'] = 'mesh.su2'
            (staging / f'{name}.cfg').write_text(config, encoding='utf-8', newline='\n')
            write_json(staging / f'{name}.json', audit)
            records.append(dict(name=name, values=values, config_sha256=digest(staging / f'{name}.cfg'),
                                audit_sha256=digest(staging / f'{name}.json'), owned_run_issue=owned_run_issue(config)))
        write_json(staging / 'study.json', dict(format=FORMAT, schema_version=1, snapshot=snapshot,
            axes=dict(speed=speed, alpha=alpha, beta=beta), timeout_seconds=timeout_seconds,
            mesh_sha256=original_pin, points=records))
        write_json(staging / 'receipt.json', dict(study_sha256=digest(staging / 'study.json')))
        check_cancel(cancel)
        if target.exists():
            raise FileExistsError('Choose a new study folder.')
        staging.rename(target)
    return inspect_study(target)


def inspect_study(root):
    root = Path(root).absolute()
    manifest = local(root, 'study.json')
    if read_json(local(root, 'receipt.json')) != dict(study_sha256=digest(manifest)):
        raise ValueError('Study inputs changed after preparation.')
    study = read_json(manifest)
    if study.get('format') != FORMAT or study.get('schema_version') != 1:
        raise ValueError('Choose a prepared Analyze parameter study.')
    expected = matrix(study['snapshot'], **study['axes'])
    if (len(study['points']) != len(expected) or digest(local(root, 'mesh.su2')) != study['mesh_sha256']):
        raise ValueError('Captured mesh or study matrix changed.')
    for index, (point, values) in enumerate(zip(study['points'], expected)):
        name = f'point-{index:04d}'
        if point['name'] != name or point['values'] != values:
            raise ValueError('Captured study point changed.')
        for suffix, key in (('cfg', 'config_sha256'), ('json', 'audit_sha256')):
            if digest(local(root, f'{name}.{suffix}')) != point[key]:
                raise ValueError('Captured case changed: ' + name)
        audit = read_json(local(root, f'{name}.json'))
        if audit['config_sha256'] != point['config_sha256'] or audit['mesh']['sha256'] != study['mesh_sha256']:
            raise ValueError('Captured case and mesh disagree: ' + name)
    return study


def attempts(root, name):
    """Attempts are retained separately; a stopped/interrupted attempt is never resumed."""
    folder = local(Path(root), f'runs/{name}')
    if not folder.exists():
        return []
    found = []
    for child in sorted(folder.iterdir()):
        if child.name.startswith('attempt-') and child.name[8:].isdigit():
            record = local(Path(root), f'runs/{name}/{child.name}/attempt.json')
            if record.is_file():
                found.append((child, read_json(record)))
    return found


def save_point(root, name, output):
    """Export an ordinary portable case, including physics not admitted in-app."""
    from .cfd_transfer import write_3d_case
    study = inspect_study(root)
    if not any(p['name'] == name for p in study['points']):
        raise ValueError('Select a captured study point.')
    root = Path(root)
    return write_3d_case(Path(output), local(root, 'mesh.su2'),
        local(root, name + '.cfg').read_text(encoding='utf-8'), read_json(local(root, name + '.json')))


def last_coefficients(path):
    from .cfd_results import read_result_table
    if not path.is_file():
        return {}
    try:
        table = read_result_table(path)
        result = {}
        for key in ('CL', 'CD', 'CMy'):
            column = table.column(key)
            values = table.numeric.get(column, ())
            if values and math.isfinite(values[-1]):
                result[key] = values[-1]
        return result
    except (OSError, ValueError, IndexError):
        return {}  # Output availability never changes execution/convergence status.


def run_point(root, name, *, executable, threads=1, confirmed_mesh_frame=False, retry=False, cancel=None, progress=None):
    from whisper.execution_campaign import _campaign_lock
    from whisper.legacy_owned_run import execute_saved_case, read_saved_case
    from .cfd_transfer import write_3d_case
    root = Path(root).absolute()
    with _campaign_lock(root, cancel=cancel, timeout_seconds=0):
        study = inspect_study(root)
        point = next((p for p in study['points'] if p['name'] == name), None)
        if point is None:
            raise ValueError('Select a captured study point.')
        if not confirmed_mesh_frame:
            raise ValueError('Confirm metre coordinates: forward -x, right +y, up +z.')
        if point['owned_run_issue']:
            raise ValueError('Saved configuration cannot run in the current Windows runner: ' + point['owned_run_issue'])
        previous = attempts(root, name)
        if previous and not retry:
            raise ValueError('This point has an attempt already. Use Retry selected to retain it and start a fresh attempt.')
        check_cancel(cancel)
        parent = local(root, f'runs/{name}')
        parent.mkdir(parents=True, exist_ok=True)
        # Skip incomplete attempt folders too, including an interrupted capture.
        index = 1
        while (parent / f'attempt-{index:04d}').exists():
            index += 1
        attempt = local(root, f'runs/{name}/attempt-{index:04d}')
        attempt.mkdir()
        record = dict(point=name, execution='running', numerical='not_assessed', physical='not_assessed')
        def save_record():
            temporary = attempt / 'attempt.pending.json'
            write_json(temporary, record)
            temporary.replace(attempt / 'attempt.json')
        save_record()
        try:
            config = local(root, name + '.cfg').read_text(encoding='utf-8')
            audit = read_json(local(root, name + '.json'))
            source = write_3d_case(attempt / 'source', local(root, 'mesh.su2'), config, audit)
            _, _, _, pins = read_saved_case(source, 'case.json')
            result = execute_saved_case(source, attempt / 'capsule', executable=executable, threads=threads,
                confirmed_mesh_frame=True, timeout_seconds=study['timeout_seconds'], cancel=cancel, progress=progress,
                expected_source_pins={str(path): pin for path, pin in pins.items()})
            record.update(execution=result['execution'])
            record['coefficients'] = last_coefficients(attempt / 'capsule/native_case/history.csv')
            save_record()
            return result
        except Exception as exc:
            record.update(execution='cancelled' if cancel is not None and cancel.is_set() else 'failed', error=str(exc))
            save_record()
            raise


def point_summary(root, point):
    rows = attempts(root, point['name'])
    record = rows[-1][1] if rows else {}
    return dict(name=point['name'], **point['values'], execution=record.get('execution', 'prepared'),
                attempts=len(rows), numerical='not_assessed', physical='not_assessed', error=record.get('error', ''),
                **{key: record.get('coefficients', {}).get(key, '') for key in ('CL', 'CD', 'CMy')})


def export_csv(root, output):
    study = inspect_study(root)
    axis = 'INC_SPEED' if 'INC_SPEED' in study['points'][0]['values'] else 'MACH_NUMBER'
    with Path(output).open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['name', axis, 'AOA', 'SIDESLIP_ANGLE', 'execution',
                                                   'attempts', 'CL', 'CD', 'CMy', 'numerical', 'physical', 'error'])
        writer.writeheader()
        writer.writerows(point_summary(root, p) for p in study['points'])
