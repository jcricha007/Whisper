"""Portable, validated viewing parameters; never executable ParaView state."""
import json
import math
from pathlib import Path

MODES = ('Surface', 'Mesh edges', 'Slice X', 'Slice Y', 'Slice Z', 'Clip X', 'Clip Y', 'Clip Z', 'Streamlines')


def validate_state(value):
    if not isinstance(value, dict) or value.get('schema_version') != 1:
        raise ValueError('Expected WHISPER view preset version 1')
    mode = value.get('mode', 'Surface')
    if mode not in MODES:
        raise ValueError('Unsupported display mode')
    result = {'schema_version': 1, 'mode': mode}
    for name, default, low, high in (('slice', 50, 0, 100), ('yaw', 45, -36000, 36000),
                                    ('pitch', 25, -85, 85), ('zoom', 1, .05, 20)):
        number = value.get(name, default)
        if isinstance(number, bool) or not isinstance(number, (float, int)) or not math.isfinite(number) or not low <= number <= high:
            raise ValueError(f'Invalid {name}')
        result[name] = number
    pan = value.get('pan', [0, 0])
    if (not isinstance(pan, list) or len(pan) != 2 or any(isinstance(n, bool) or not isinstance(n, (int, float)) or not math.isfinite(n) or abs(n) > 10 for n in pan)):
        raise ValueError('Pan must contain two finite viewport offsets between -10 and 10')
    result['pan'] = pan
    field = value.get('field')
    if field is not None and (not isinstance(field, list) or len(field) != 2 or field[0] not in ('POINTS', 'CELLS') or
                              not isinstance(field[1], str) or not field[1]):
        raise ValueError('Invalid field association/name')
    result['field'] = field
    limits = value.get('color_range')
    if limits is not None:
        if not isinstance(limits, list) or len(limits) != 2 or any(isinstance(n, bool) or not isinstance(n, (float,int)) or not math.isfinite(n) for n in limits) or limits[0] >= limits[1]:
            raise ValueError('Color minimum must be less than maximum; both must be finite')
    selected_time = value.get('time')
    if selected_time is not None and (isinstance(selected_time, bool) or not isinstance(selected_time, (int, float)) or not math.isfinite(selected_time)):
        raise ValueError('Invalid dataset time')
    seed = value.get('seed', [0,0,0])
    if not isinstance(seed, list) or len(seed) != 3 or any(isinstance(n,bool) or not isinstance(n,(int,float)) or not math.isfinite(n) for n in seed):
        raise ValueError('Seed/probe coordinates must be three finite values')
    result['seed'] = seed
    for key, default in (('radius', .1), ('length', 1)):
        number = value.get(key, default)
        if isinstance(number, bool) or not isinstance(number,(int,float)) or not math.isfinite(number) or number <= 0:
            raise ValueError('Streamline radius and length must be positive finite values')
        result[key] = number
    result['time'] = selected_time
    result['color_range'] = limits
    return result


def save_state(path, value):
    Path(path).write_text(json.dumps(validate_state(value), indent=2), encoding='utf-8')


def load_state(path):
    path = Path(path)
    if path.stat().st_size > 65536:
        raise ValueError('View preset exceeds 64 KiB')
    return validate_state(json.loads(path.read_text(encoding='utf-8')))
