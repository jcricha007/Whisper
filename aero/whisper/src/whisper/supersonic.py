"""Captured steady perfect-gas Mach/angle studies using canonical SU2 services.

This is workflow support, not a qualified aerodynamic or heating envelope.
"""
from __future__ import annotations

import csv
import itertools
import tempfile
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from .execution_campaign import (create_execution_campaign, execution_campaign_status,
    advance_execution_campaign, retry_execution_campaign_case)
from .models import StrictModel
from .preparation import prepare_3d
from .project_setup import ProjectSetup
from .qualification.capture import digest, local, read_json, check_cancel
from .service import write_json


class SupersonicStudy(StrictModel):
    format: Literal['whisper-supersonic-study'] = 'whisper-supersonic-study'
    schema_version: Literal['1.0'] = '1.0'
    setup: ProjectSetup
    mach: list[float] = Field(default_factory=lambda: [1.5, 2, 2.5], min_length=1, max_length=10)
    alpha_deg: list[float] = Field(default_factory=lambda: [0], min_length=1, max_length=10)
    beta_deg: list[float] = Field(default_factory=lambda: [0], min_length=1, max_length=10)
    timeout_seconds: float = Field(default=300, gt=0, le=900)
    viscous_mesh_reviewed: bool = False

    @model_validator(mode='after')
    def envelope(self):
        for values, low, high, name in ((self.mach, 1, 5, 'Mach'),
                (self.alpha_deg, -90, 90, 'alpha'), (self.beta_deg, -90, 90, 'beta')):
            if len(set(values)) != len(values) or any(v < low or v > high for v in values):
                raise ValueError(f'{name}: unique values in {low}..{high} required.')
        if any(m <= 1 for m in self.mach):
            raise ValueError('Supersonic studies require Mach > 1; transonic studies use the general workbench.')
        if len(self.mach) * len(self.alpha_deg) * len(self.beta_deg) > 10:
            raise ValueError('A local study is limited to 10 Mach/alpha/beta combinations.')
        if self.setup.solver == 'RANS' and not self.viscous_mesh_reviewed:
            raise ValueError('RANS requires explicit review of an external boundary-layer mesh and wall resolution.')
        return self

    def points(self):
        return list(itertools.product(self.mach, self.alpha_deg, self.beta_deg))


def _outside_capture(output):
    output = Path(output).absolute()
    local(output.parent, output.name)
    for parent in output.parents:
        if any((parent / marker).exists() for marker in
               ('receipt.json', 'study-receipt.json', 'campaign.json', 'execution.json')):
            raise ValueError('Choose an output outside retained captures; their evidence must not be changed.')
    return output


def prepare_study(request: SupersonicStudy, output: Path, *, base: Path | None = None, cancel=None):
    output = _outside_capture(output)
    if output.exists():
        raise ValueError('Choose a new study folder; existing evidence is never overwritten.')
    output.parent.mkdir(parents=True, exist_ok=True)
    # Publish only after every point has passed the same canonical mesh/config audits.
    with tempfile.TemporaryDirectory(prefix='.supersonic-', dir=output.parent) as temporary:
        staging = Path(temporary)
        cases = []
        for index, (mach, alpha, beta) in enumerate(request.points()):
            check_cancel(cancel)
            name = f'point-{index:03d}'
            values = request.setup.model_dump() | dict(case_id=name, mach=mach, alpha_deg=alpha, beta_deg=beta)
            case, recipe = ProjectSetup.model_validate(values).contracts(base)
            source = staging / f'{name}.json'
            write_json(source, case.model_dump(mode='json'))
            prepare_3d(source, recipe, staging / name)
            cases.append(dict(name=name, prepared_package=name))
        write_json(staging / 'request.json', dict(cases=cases, timeout_seconds=request.timeout_seconds))
        campaign = staging / 'study'
        create_execution_campaign(staging / 'request.json', campaign, capture_sources=True)
        write_json(campaign / 'study.json', request.model_dump(mode='json'))
        write_json(campaign / 'study-receipt.json', dict(format='whisper-supersonic-receipt',
            schema_version='1.0', study_sha256=digest(campaign / 'study.json'),
            campaign_sha256=digest(campaign / 'campaign.json')))
        inspect_study(campaign)
        check_cancel(cancel)
        if output.exists():
            raise ValueError('Study output appeared during preparation; refusing to replace it.')
        campaign.rename(output)
    return inspect_study(output)


def inspect_study(root):
    root = Path(root).absolute()
    receipt = read_json(local(root, 'study-receipt.json'))
    expected = dict(format='whisper-supersonic-receipt', schema_version='1.0',
        study_sha256=digest(local(root, 'study.json')), campaign_sha256=digest(local(root, 'campaign.json')))
    if receipt != expected:
        raise ValueError('Supersonic study receipt or captured inputs changed.')
    request = SupersonicStudy.model_validate(read_json(local(root, 'study.json')))
    config = read_json(local(root, 'campaign.json'))
    if config.get('source_root') != '@captured' or config.get('timeout_seconds') != request.timeout_seconds:
        raise ValueError('Study execution must use captured sources and the declared timeout.')
    state = execution_campaign_status(root)
    if len(state['cases']) != len(request.points()):
        raise ValueError('Study point count differs from captured campaign.')
    rows = []
    for index, (item, point) in enumerate(zip(state['cases'], request.points())):
        name = f'point-{index:03d}'
        if item['name'] != name or item['prepared_package'] != name:
            raise ValueError('Study point order differs from captured campaign.')
        package = local(root / 'sources', name)
        values = request.setup.model_dump() | dict(case_id=name, mesh=str(package / 'native/mesh.su2'),
            mach=point[0], alpha_deg=point[1], beta_deg=point[2])
        case, recipe = ProjectSetup.model_validate(values).contracts()
        case.geometry.uri = 'native/mesh.su2'
        case.physics_recipe = 'steady-3d-' + recipe.solver.lower() + ('-' + recipe.turbulence.lower() if recipe.solver == 'RANS' else '')
        if (read_json(package / 'case.json') != case.model_dump(mode='json')
                or read_json(package / 'recipe.json') != recipe.model_dump(mode='json')):
            raise ValueError('Captured point differs from declared Mach/angle/physics setup.')
        row = dict(name=name, mach=point[0], alpha_deg=point[1], beta_deg=point[2],
            status=item['status'], execution='not_run', numerical_checks='not_assessed',
            physical_validation='not_assessed', coefficients={}, attempts=item['attempts'], error=item['error'])
        if item['status'] in {'passed', 'reviewed_failed'}:
            run = local(root, item['latest_attempt']) / 'run'
            job = read_json(run / 'job.json')
            row.update(execution=job['execution'], numerical_checks=job['numerical_checks'],
                coefficients=read_json(run / 'result.json')['coefficients'])
        rows.append(row)
    return dict(format='whisper-supersonic-report', schema_version='1.0', status=state['status'],
        physical_validation='not_assessed', model='steady calorically perfect gas; constant viscosity',
        scope='Mach > 1 through 5 is a workflow input bound, not a validated envelope. No real-gas chemistry, heating qualification, transition or unsteady buffet.',
        points=rows)


def advance_study(root, *, executable=None, cancel=None):
    inspect_study(root)
    advance_execution_campaign(root, executable=executable, cancel=cancel)
    return inspect_study(root)


def retry_point(root, name, *, cancel=None):
    inspect_study(root)
    retry_execution_campaign_case(root, name, cancel=cancel)
    return inspect_study(root)


def export_csv(root, output):
    output = _outside_capture(output)
    report = inspect_study(root)
    columns = ['name', 'mach', 'alpha_deg', 'beta_deg', 'status', 'execution', 'numerical_checks',
        'physical_validation', 'attempts', 'lift', 'drag', 'side_force', 'rolling_moment', 'pitching_moment', 'yawing_moment', 'error']
    with Path(output).open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for point in report['points']:
            row = dict(point); coefficients = row.pop('coefficients'); row.update(coefficients)
            writer.writerow(row)
    return report
