"""Reviewed primary-source identities; no reference data are bundled."""
from copy import deepcopy

COMMIT = '20a39f549dbff988a6accc421ac84dafc4487695'
BASE = f'https://raw.githubusercontent.com/TMBWG/turbmodels/{COMMIT}/'


def _asset(path, digest, role):
    return {'path': path, 'sha256': digest, 'url': BASE+path, 'role': role}


_CASES = {
    'tmr-flatplate-sa': {
        'title': 'TMR 2D zero-pressure-gradient flat plate, SA verification',
        'source': 'https://tmbwg.github.io/turbmodels/flatplate_sa.html',
        'dimension': 2, 'geometry_variant': 'TMR plate x=0..2, grid unit=1 m',
        'conditions': {'mach': .2, 'reynolds_per_metre': 5e6, 'alpha_deg': 0.0},
        'required_turbulence_model': 'SA',
        'wall_axis': 'x_over_l', 'wall_bins': [0, .1, .5, .9, 1],
        'reference_kind': 'code_verification',
        'notes': ['CFL3D/FUN3D reference solutions are not experimental measurements.',
                  'Compressible low-Mach case; an incompressible substitution requires a separate comparison.',
                  'Plate length is 2 grid units; source Cf coordinates use grid x, not x/L.',
                  'Velocity reference file contains log10(y+), not y+.'],
        'assets': [
            _asset('FlatPlate/SA/cf_plate.dat', 'f2995d18cb4f5d603f63ecfe609044844ef45fb3af3a7373923048eb3d364577', 'surface-Cf: multiple named code zones'),
            _asset('FlatPlate/SA/cf_convergence.dat', '966a9f9c8036c3c6d8a1f2c4f1744b6a79f395f5986c8a2b37941803faf67695', 'nested-grid Cf at x=0.970084071'),
            _asset('FlatPlate/SA/flatplate_u+y+.dat', 'acac7c1a7038a385b9032f79e0bf72e1d8f43f04e95477bcf995f44494c3715f', 'CFL3D log10(y+) and u+ at x=0.97008'),
        ],
    },
    'tmr-onera-m6-2308': {
        'title': 'TMR ONERA M6 numerical geometry, case 2308',
        'source': 'https://tmbwg.github.io/turbmodels/onerawingnumerics_val.html',
        'dimension': 3, 'geometry_variant': 'TMR ONERA M6 sharp trailing edge, root chord=1',
        'conditions': {'mach': .84, 'reynolds_root_chord': 14.6e6, 'alpha_deg': 3.06, 'temperature_k': 300.0},
        'required_turbulence_model': None,
        'wall_axis': 'eta', 'wall_bins': [0, .2, .44, .65, .8, .9, .96, .99, 1],
        'reference_kind': 'experiment_with_geometry_difference',
        'notes': ['Sharp numerical trailing edge differs from the original blunt experimental geometry.',
                  'Source STP/IGS are in mm; the normalized numerical case has root chord=1.',
                  'Experimental file Mach=0.8395 and Re_MAC=11.72e6; numerical target Mach=0.84 and Re_root=14.6e6.',
                  'Cp stations eta=.2,.44,.65,.8,.9,.96,.99; .96 replaces the historical erroneous .95.',
                  'Cp reference capture alone does not establish force or wall-resolution accuracy.'],
        'assets': [_asset('Onerawingnumerics_val/case_2308.dat', '020c5fcc58060737024eb87d9404f56bc563f3f6f15e337675c47477fa91f0d0', 'experimental Cp: section/tap/x/L/z/L/Cp')],
    },
}


def catalog(benchmark=None):
    cases = deepcopy(_CASES)
    for case in cases.values():
        case['source_commit'] = COMMIT
        case['source_repository'] = 'https://github.com/TMBWG/turbmodels'
        case['source_terms'] = 'Retain source attribution; review data-specific redistribution terms before republishing captured assets.'
    return cases if benchmark is None else cases[benchmark]
