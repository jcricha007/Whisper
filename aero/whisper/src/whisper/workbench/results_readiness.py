"""Explain result evidence and next actions; never grant solver admission."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from statistics import fmean

from .cfd_results import normalized


@dataclass(frozen=True)
class TrendCriteria:
    samples: int = 100
    maximum_log10_residual: float = -6.0
    maximum_relative_force_change: float = .01
    coefficient_floor: float = .01

    def validate(self):
        if isinstance(self.samples, bool) or not isinstance(self.samples, int) or self.samples < 2:
            raise ValueError('Use at least two samples in each comparison window.')
        if not math.isfinite(self.maximum_log10_residual) or self.maximum_log10_residual >= 0:
            raise ValueError('The log10 residual criterion must be finite and negative.')
        if not math.isfinite(self.maximum_relative_force_change) or self.maximum_relative_force_change <= 0:
            raise ValueError('The relative force criterion must be finite and positive.')
        if not math.isfinite(self.coefficient_floor) or self.coefficient_floor <= 0:
            raise ValueError('The coefficient normalization floor must be finite and positive.')


ACTIONS = {
    'residuals': 'Inspect every active equation residual and extend the same-mesh run; a low displayed residual alone does not prove convergence.',
    'forces': 'Compare adjacent force windows and a longer run with unchanged inputs. Near-zero coefficients use the declared normalization floor.',
    'conservation': 'Acquire signed boundary mass fluxes and review mass imbalance against a declared tolerance.',
    'wall_resolution': 'Review full-wall y+ and layer coverage against the selected wall treatment; point samples cannot establish wall-area coverage.',
    'mesh_quality': 'Inspect cell volumes, skewness, non-orthogonality and boundary/layer coverage from the mesh used for this run.',
    'grid_sensitivity': 'Run a controlled systematically refined mesh family with unchanged geometry, physics and convergence targets.',
    'domain_sensitivity': 'Compare an expanded domain while holding geometry, near-wall resolution, physics and convergence targets fixed.',
}


def _check(key, status, detail):
    return dict(key=key, status=status, detail=detail, action=ACTIONS[key])


def iteration_column(table):
    # SU2 writes Outer_Iter before Inner_Iter even when the former stays at zero.
    for alias in ("Inner_Iter", "Iteration", "Iter", "Outer_Iter"):
        name = table.column(alias)
        if name is not None:
            return name
    return None


def _force_trends(selected, criteria):
    """Keep raw changes separate from the dimensionless pass criteria."""
    values = {}
    for name, series in selected.items():
        previous, current = series[:criteria.samples], series[criteria.samples:]
        scale = max(abs(value) for value in series) or 1
        current_mean = fmean(value/scale for value in current) * scale
        previous_mean = fmean(value/scale for value in previous) * scale
        denominator = max(abs(current_mean), criteria.coefficient_floor)
        row = dict(relative_mean_change=abs(current_mean/denominator-previous_mean/denominator),
                   relative_tail_range=max(current)/denominator-min(current)/denominator,
                   previous_mean=previous_mean, tail_mean=current_mean,
                   mean_change=current_mean-previous_mean, tail_range=max(current)-min(current))
        if normalized(name) == 'cd':
            row.update(mean_change_counts=row['mean_change']*10000, tail_range_counts=row['tail_range']*10000)
        if not all(math.isfinite(value) for value in row.values()):
            return None
        values[name] = row
    return values


def _force_summary(values, criteria):
    drift = max(values, key=lambda key: values[key]['relative_mean_change'])
    spread = max(values, key=lambda key: values[key]['relative_tail_range'])
    limit = criteria.maximum_relative_force_change
    change = values[drift]['relative_mean_change']
    span = values[spread]['relative_tail_range']
    parts = [f'Largest mean shift {drift} {change:.3%}, largest range {spread} {span:.3%} '
             f'(limit {limit:.3%}).']
    for name, row in values.items():
        if normalized(name) == 'cd':
            parts.append(f"CD changed by {row['mean_change_counts']:+.4g} drag counts "
                         f"with a range of {row['tail_range_counts']:.4g} counts.")
        elif normalized(name) == 'cmy':
            parts.append(f"CMy changed by {row['mean_change']:+.4g} with a range of {row['tail_range']:.4g}.")
    parts.append(f'Each window has {criteria.samples} samples. Relative changes use the larger '
                 f'of the absolute final mean and {criteria.coefficient_floor:g}.')
    return max(change, span) <= limit, ' '.join(parts)


def review_table(table, criteria=None):
    """Advisory checks of the complete loaded snapshot, not plotted/downsampled rows."""
    criteria = criteria or TrendCriteria()
    criteria.validate()
    checks = {key: _check(key, 'missing', 'No linked evidence in the selected result table.') for key in ACTIONS}
    metrics = {}
    if table is None:
        return _report(None, criteria, checks, metrics, [])
    warnings = list(table.warnings)
    if table.spatial:
        checks['residuals'] = _check('residuals', 'not assessed', 'A spatial table is not an iteration history.')
        checks['forces'] = _check('forces', 'not assessed', 'A spatial table is not an iteration history.')
    elif table.transient:
        checks['residuals'] = _check('residuals', 'not assessed', 'Transient histories require convergence within each physical step.')
        checks['forces'] = _check('forces', 'not assessed', 'Transient results require startup exclusion, statistical stationarity and time-step sensitivity.')
    else:
        residuals = [name for name in table.numeric if normalized(name).startswith('rms')]
        forces = [name for name in table.numeric if normalized(name) in {'cl', 'cd', 'csf', 'cfx', 'cfy', 'cfz', 'cmx', 'cmy', 'cmz'}]
        iteration = iteration_column(table)
        counters = table.numeric[iteration][-2*criteria.samples:] if iteration else ()
        ordered = bool(counters) and all(math.isfinite(v) for v in counters) and all(b > a for a, b in zip(counters, counters[1:]))
        for key, columns in (('residuals', residuals), ('forces', forces)):
            if not columns:
                continue
            count = min(len(table.numeric[name]) for name in columns)
            needed = criteria.samples if key == 'residuals' else 2 * criteria.samples
            if count < needed:
                checks[key] = _check(key, 'insufficient', f'{count} rows available; {needed} required by the declared criteria.')
                continue
            if not ordered:
                checks[key] = _check(key, 'not assessed', 'A finite, strictly increasing iteration counter is required; select one continuous history segment.')
                continue
            if len({normalized(name) for name in columns}) != len(columns):
                checks[key] = _check(key, 'blocked', 'Ambiguous duplicate normalized column names.')
                continue
            selected = {name: table.numeric[name][-needed:] for name in columns}
            if not all(math.isfinite(value) for values in selected.values() for value in values):
                checks[key] = _check(key, 'blocked', 'Missing/nonfinite values in the required history window; no sample is omitted.')
                continue
            if key == 'residuals':
                values = {name: max(series) for name, series in selected.items()}
                met = all(value <= criteria.maximum_log10_residual for value in values.values())
                metrics[key] = values
                detail = f'Largest window log10 RMS residual: {max(values.values()):.6g}; criterion ≤ {criteria.maximum_log10_residual:g}. Only reported equations are assessed.'
            else:
                values = _force_trends(selected, criteria)
                if values is None:
                    checks[key] = _check(key, 'blocked', 'Coefficient comparison exceeds finite numerical range.')
                    continue
                metrics[key] = values
                met, detail = _force_summary(values, criteria)
            checks[key] = _check(key, 'criterion met' if met else 'needs review', detail)
        if warnings:
            # The parser may omit partial rows. A criterion cannot become a pass
            # because the latest malformed row vanished from its numeric window.
            for key in ('residuals', 'forces'):
                if checks[key]['status'] == 'criterion met':
                    checks[key] = _check(key, 'needs review', checks[key]['detail'] + ' Source warnings prevent accepting this snapshot.')
    if table.y_plus:
        ys = table.numeric[table.y_plus]
        finite = [value for value in ys if math.isfinite(value) and value >= 0]
        metrics['y_plus'] = dict(valid=len(finite), total=len(ys), minimum=min(finite) if finite else None,
                                 maximum=max(finite) if finite else None)
        checks['wall_resolution'] = _check('wall_resolution', 'needs review',
            f'{len(finite)}/{len(ys)} valid point y+ samples. Wall treatment, face areas and complete layer coverage are not established by this table.')
    return _report(str(table.path), criteria, checks, metrics, warnings)


def _report(source, criteria, checks, metrics, warnings):
    return dict(schema_version=1, kind='whisper-results-readiness-diagnostic', source=source,
                status='incomplete', scope='Advisory snapshot review only; not convergence certification, solver admission, or physical validation.',
                criteria=asdict(criteria), checks=list(checks.values()), metrics=metrics, warnings=warnings,
                next_action=next(row['action'] for row in checks.values() if row['status'] != 'criterion met'))


def replay_benchmark(source):
    """Delegate to existing sealed-source reviewers; never trust a cached report."""
    from pathlib import Path
    from ..qualification.capture import verify
    source = Path(source).resolve()
    receipt = verify(source)
    kind = receipt.get('kind')
    from ..qualification.native_wing import KIND as WING_KIND
    from ..qualification.wing_flow import KIND as FLOW_KIND
    if kind in {WING_KIND, FLOW_KIND}:
        from ..qualification.wing_readiness import review_wing_readiness
        return review_wing_readiness(source)
    # The generic reviewer validates benchmark identity, artifacts and raw tables.
    from ..qualification.review import review_run
    return review_run(source)
