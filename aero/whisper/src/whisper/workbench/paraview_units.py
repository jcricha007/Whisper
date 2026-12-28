"""Conservative labels for saved SU2 fields; never rescale solver values."""
from pathlib import Path


def field_units(path, name):
    key = ''.join(c for c in name.lower() if c.isalnum())
    if key in {'mach', 'machnumber', 'pressurecoefficient', 'cp', 'yplus', 'skinfrictioncoefficient'}:
        return 'dimensionless'
    config = Path(path).parent / 'case.cfg'
    try:
        if config.stat().st_size > 1024 * 1024:
            return 'units unspecified'
        values = {}
        for line in config.read_text(encoding='utf-8-sig').splitlines():
            line = line.split('%', 1)[0]
            if '=' in line:
                k, v = line.split('=', 1)
                values[k.strip().upper()] = v.strip().upper()
    except (OSError, UnicodeError):
        return 'units unspecified'
    if (values.get('SOLVER') not in {'EULER', 'NAVIER_STOKES', 'RANS'}
            or values.get('SYSTEM_MEASUREMENTS') != 'SI'
            or values.get('REF_DIMENSIONALIZATION') != 'DIMENSIONAL'):
        return 'units unspecified'
    units = {'pressure': 'Pa', 'temperature': 'K', 'density': 'kg/m^3',
             'velocity': 'm/s', 'velocityx': 'm/s', 'velocityy': 'm/s', 'velocityz': 'm/s',
             'laminarviscosity': 'Pa s', 'eddyviscosity': 'Pa s'}
    return units.get(key, 'units unspecified')
