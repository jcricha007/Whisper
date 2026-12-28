"""Turn three passed import-campaign cases into a self-contained GCI study."""
from __future__ import annotations

import shutil
import tempfile
import re
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from whisper.models import StrictModel
from whisper.service import write_json
from .campaign import campaign_status
from .capture import copy_file, digest, local, read_json, seal, verify, verify_benchmark
from .models import StudyRequest
from .study import review_study, run_study


class CampaignStudyRequest(StrictModel):
    format: Literal['whisper-campaign-three-grid-study'] = 'whisper-campaign-three-grid-study'
    schema_version: Literal['1.0'] = '1.0'
    campaign: str = Field(min_length=1)
    coarse: str = Field(min_length=1)
    medium: str = Field(min_length=1)
    fine: str = Field(min_length=1)
    minimum_refinement_ratio: float = Field(default=1.3, gt=1)
    maximum_fine_gci_fraction: float = Field(default=.05, gt=0)
    maximum_asymptotic_deviation: float = Field(default=.1, gt=0, lt=1)
    maximum_observed_order: float = Field(default=5, gt=0, le=20)
    timeout_seconds: float = Field(default=30, gt=0, le=300)

    @model_validator(mode='after')
    def distinct_cases(self):
        if len({self.coarse, self.medium, self.fine}) != 3:
            raise ValueError('Campaign study requires three distinct named cases.')
        return self


def _selected(state, request):
    by_name = {case['name']: case for case in state['cases']}
    names = [request.coarse, request.medium, request.fine]
    if any(name not in by_name for name in names):
        raise ValueError('Campaign study selected an unknown case.')
    rows = [by_name[name] for name in names]
    if state['status'] != 'complete' or any(row['status'] != 'passed' for row in rows):
        raise ValueError('Campaign study requires a complete campaign and three passed cases.')
    return rows


def _copytree(source, destination):
    shutil.copytree(source, destination, symlinks=True,
                    copy_function=lambda src, dst: copy_file(Path(src), Path(dst)))
    verify(destination)


def _study_request(request):
    return StudyRequest(benchmark_capture='benchmark', coarse='coarse', medium='medium', fine='fine',
        minimum_refinement_ratio=request.minimum_refinement_ratio,
        maximum_fine_gci_fraction=request.maximum_fine_gci_fraction,
        maximum_asymptotic_deviation=request.maximum_asymptotic_deviation,
        maximum_observed_order=request.maximum_observed_order,
        timeout_seconds=request.timeout_seconds)


def run_campaign_study(request_path, output):
    request_path = Path(request_path).absolute()
    if request_path.is_symlink():
        raise ValueError('Symlink campaign-study request is not admitted.')
    request_hash = digest(request_path)
    request = CampaignStudyRequest.model_validate(read_json(request_path))
    campaign = local(request_path.parent, request.campaign)
    output = Path(output).absolute().resolve()
    if output == campaign.resolve() or output.is_relative_to(campaign.resolve()):
        raise ValueError('Campaign study output cannot be inside its source campaign.')
    state_before = campaign_status(campaign)
    selected = _selected(state_before, request)
    source_hashes = {'source_request_sha256': digest(campaign/'source-request.json'),
                     'campaign_config_sha256': digest(campaign/'campaign.json')}
    selected_hashes = {row['name']: digest(local(campaign, row['latest_attempt'])/'capture/receipt.json')
                       for row in selected}
    benchmark_hash = digest(campaign/'benchmark/receipt.json')

    with tempfile.TemporaryDirectory(prefix='whisper-campaign-study-') as temporary:
        staging = Path(temporary)
        _copytree(campaign/'benchmark', staging/'benchmark')
        if digest(staging/'benchmark/receipt.json') != benchmark_hash:
            raise ValueError('Copied benchmark differs from the selected campaign receipt.')
        for label, row in zip(('coarse', 'medium', 'fine'), selected):
            _copytree(local(campaign, row['latest_attempt'])/'capture', staging/label)
            if digest(staging/label/'receipt.json') != selected_hashes[row['name']]:
                raise ValueError('Copied run differs from the selected campaign receipt: '+row['name'])
        study = _study_request(request)
        write_json(staging/'study-request.json', study.model_dump(mode='json'))
        report = run_study(staging/'study-request.json', output)

    state_after = campaign_status(campaign)
    selected_after = _selected(state_after, request)
    if (state_after != state_before
            or selected_hashes != {row['name']: digest(local(campaign, row['latest_attempt'])/'capture/receipt.json')
                                   for row in selected_after}
            or benchmark_hash != digest(campaign/'benchmark/receipt.json')):
        raise ValueError('Source campaign changed while the study was captured.')
    if digest(request_path) != request_hash:
        raise ValueError('Campaign-study request changed while evidence was captured.')
    shutil.copyfile(request_path, output/'campaign-source.json')
    if (digest(output/'campaign-source.json') != request_hash
            or CampaignStudyRequest.model_validate(read_json(output/'campaign-source.json')) != request):
        raise ValueError('Copied campaign-study request differs from the admitted request.')
    link = {'format': 'whisper-campaign-study-link', 'schema_version': '1.0',
            'benchmark': state_before['benchmark'],
            'case_names': {'coarse': request.coarse, 'medium': request.medium, 'fine': request.fine},
            'embedded_run_receipt_sha256': {
                label: selected_hashes[row['name']]
                for label, row in zip(('coarse', 'medium', 'fine'), selected)},
            'embedded_benchmark_receipt_sha256': benchmark_hash,
            'source_campaign_hashes': source_hashes,
            'self_contained_replay': True,
            'physical_validation': 'not_assessed'}
    write_json(output/'campaign-link.json', link)
    (output/'receipt.json').unlink()
    seal(output, 'three-grid-study')
    review_campaign_study(output)
    return report


def review_campaign_study(root):
    root = Path(root).absolute()
    report = review_study(root)
    request = CampaignStudyRequest.model_validate(read_json(root/'campaign-source.json'))
    embedded = StudyRequest.model_validate(read_json(root/'study.json'))
    paths = {'benchmark_capture', 'coarse', 'medium', 'fine'}
    if embedded.model_dump(exclude=paths) != _study_request(request).model_dump(exclude=paths):
        raise ValueError('Campaign-study policy differs from the embedded study request.')
    link = read_json(root/'campaign-link.json')
    if set(link) != {'format', 'schema_version', 'benchmark', 'case_names',
                     'embedded_run_receipt_sha256', 'embedded_benchmark_receipt_sha256',
                     'source_campaign_hashes', 'self_contained_replay', 'physical_validation'}:
        raise ValueError('Malformed campaign study linkage.')
    hashes=link.get('source_campaign_hashes')
    if (not isinstance(hashes,dict) or set(hashes)!={'source_request_sha256','campaign_config_sha256'}
            or any(not isinstance(value,str) or not re.fullmatch(r'[0-9a-f]{64}',value)
                   for value in hashes.values())):
        raise ValueError('Malformed source campaign hashes.')
    expected_names = {'coarse': request.coarse, 'medium': request.medium, 'fine': request.fine}
    expected_runs = {label: digest(root/label/'receipt.json') for label in expected_names}
    if (link['format'] != 'whisper-campaign-study-link' or link['schema_version'] != '1.0'
            or link['case_names'] != expected_names
            or link['embedded_run_receipt_sha256'] != expected_runs
            or link['embedded_benchmark_receipt_sha256'] != digest(root/'benchmark_capture/receipt.json')
            or link['benchmark'] != read_json(root/'coarse/run.json')['benchmark']
            or link['self_contained_replay'] is not True
            or link['physical_validation'] != 'not_assessed'):
        raise ValueError('Campaign study linkage differs from embedded evidence.')
    verify_benchmark(root/'benchmark_capture', link['benchmark'])
    return report
