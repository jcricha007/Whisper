"""Sealed native-to-pinned-reference profile comparisons."""
from __future__ import annotations

import csv
import hashlib
import io
import math
from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator

from whisper.models import StrictModel
from whisper.service import write_json
from .capture import (digest, fresh, local, read_json, read_run, seal,
                      verify_benchmark)
from .review import review_run

CP_STATIONS = {'.2': 1, '.44': 2, '.65': 3, '.8': 4, '.9': 5, '.96': 6, '.99': 7}
MAX_COMPARISON_BYTES = 32 * 1024 * 1024


def _bounded_bytes(path):
    if not path.is_file() or path.stat().st_size > MAX_COMPARISON_BYTES:
        raise ValueError('Comparison input exceeds the 32 MiB per-file bound.')
    with path.open('rb') as stream:
        data=stream.read(MAX_COMPARISON_BYTES+1)
    if len(data)>MAX_COMPARISON_BYTES or path.stat().st_size!=len(data):
        raise ValueError('Comparison input changed or exceeded its byte bound while reading.')
    return data


class ReferenceObservation(StrictModel):
    name: str = Field(pattern=r'^[a-z][a-z0-9-]{0,47}$')
    quantity: Literal['cf', 'cp', 'u_plus']
    native_table: str = Field(pattern=r'^[a-z][a-z0-9-]{0,47}$')
    reference_asset: str = Field(min_length=1)
    reference_zone: str = Field(min_length=1)
    normalization_scale: float = Field(gt=0)
    maximum_normalized_rmse: float = Field(gt=0)
    maximum_absolute_error: float = Field(gt=0)
    minimum_reference_coordinate_coverage: float = Field(default=.9, gt=0, le=1)



class ReferenceComparisonRequest(StrictModel):
    format: str = Field(default='whisper-reference-comparison', pattern=r'^whisper-reference-comparison$')
    schema_version: str = Field(default='1.0', pattern=r'^1\.0$')
    benchmark_capture: str
    run_capture: str
    observations: list[ReferenceObservation] = Field(min_length=1, max_length=32)

    @model_validator(mode='after')
    def unique_names(self):
        names = [item.name for item in self.observations]
        if len(set(names)) != len(names): raise ValueError('Reference observation names must be unique.')
        return self


def _reference_rows(data, observation, contract):
    rows=[]; active=False
    for raw in data.decode('utf-8-sig').splitlines():
        line=raw.strip()
        if not line: continue
        if line.lower().startswith('zone'):
            active=observation.reference_zone.lower() in line.lower();continue
        if not active: continue
        try: values=[float(value) for value in line.replace(',',' ').split()]
        except ValueError: continue
        needed=max(contract['coordinate_column'],contract['value_column'])
        if len(values)<=needed: continue
        branch_column=contract.get('branch_column')
        if branch_column is not None:
            if len(values)<=branch_column: continue
            height=values[branch_column]
            if (contract['surface_side']=='upper' and height<0
                    or contract['surface_side']=='lower' and height>0):
                continue
        coordinate=values[contract['coordinate_column']]
        if contract['reference_coordinate']=='log10_y_plus': coordinate=10**coordinate
        value=values[contract['value_column']]
        if not math.isfinite(coordinate) or not math.isfinite(value):
            raise ValueError('Reference data contain nonfinite values: '+observation.name)
        rows.append((coordinate,value))
    rows.sort()
    if len(rows)<3 or any(rows[i][0]>=rows[i+1][0] for i in range(len(rows)-1)):
        raise ValueError('Reference zone is missing, duplicated or insufficient: '+observation.name)
    return rows


def _native_rows(data):
    reader=csv.DictReader(io.StringIO(data.decode('utf-8-sig'),newline=''))
    if reader.fieldnames!=['coordinate','value']:
        raise ValueError('Native comparison CSV requires coordinate,value columns.')
    rows=[]
    for row in reader:
        try: pair=(float(row['coordinate']),float(row['value']))
        except (TypeError,ValueError) as exc: raise ValueError('Invalid native comparison row.') from exc
        if not all(math.isfinite(value) for value in pair): raise ValueError('Native comparison contains nonfinite values.')
        rows.append(pair)
    if len(rows)<3 or any(rows[i][0]>=rows[i+1][0] for i in range(len(rows)-1)):
        raise ValueError('Native coordinates must contain at least three strictly increasing points.')
    return rows


def _interpolate(rows, coordinate):
    if coordinate<rows[0][0] or coordinate>rows[-1][0]:
        raise ValueError('Native coordinate lies outside the pinned reference range.')
    for left,right in zip(rows,rows[1:]):
        if left[0]<=coordinate<=right[0]:
            if coordinate==left[0]: return left[1]
            fraction=(coordinate-left[0])/(right[0]-left[0])
            return left[1]+fraction*(right[1]-left[1])
    return rows[-1][1]


def _validate_observation(benchmark, observation, asset, native):
    path=asset['path']
    if path=='FlatPlate/SA/cf_plate.dat':
        contract={'quantity':'cf','native_coordinate':'x_grid_m','reference_coordinate':'x_grid_m',
                  'coordinate_column':0,'value_column':1,'zones':{'CFL3D','FUN3D'}}
    elif path=='FlatPlate/SA/flatplate_u+y+.dat':
        contract={'quantity':'u_plus','native_coordinate':'y_plus','reference_coordinate':'log10_y_plus',
                  'coordinate_column':0,'value_column':1,'zones':{'0.97008'}}
        # The pinned source zone is x=0.97008 grid metres, not x/L.
        # A normalized legacy field is meaningful only with its explicit L.
        if native.quantity != 'u_plus':
            raise ValueError('Observation quantity differs from the pinned asset or captured native table.')
        station_m = (native.station_x_grid_m if native.station_x_grid_m is not None
                     else native.station_x_over_l * native.station_reference_length_m)
        contract['station_x_grid_m'] = .97008
        if not math.isfinite(station_m) or abs(station_m-.97008)>1e-8:
            raise ValueError('u+ native station does not match the pinned reference station.')
    elif path=='Onerawingnumerics_val/case_2308.dat':
        if native.station_eta is None:
            raise ValueError('Cp native table requires a captured span station.')
        station=min(CP_STATIONS,key=lambda value:abs(float(value)-native.station_eta))
        if abs(float(station)-native.station_eta)>1e-12:
            raise ValueError('Cp native station is outside the pinned reference sections.')
        contract={'quantity':'cp','native_coordinate':'x_over_l','reference_coordinate':'x_over_l',
                  'coordinate_column':2,'value_column':4,'branch_column':3,
                  'surface_side':native.surface_side,'zones':{f'Section {CP_STATIONS[station]}'}}
    else:
        raise ValueError('Selected catalog asset is not admitted for profile comparison.')
    if (benchmark=='tmr-flatplate-sa') != path.startswith('FlatPlate/SA/'):
        raise ValueError('Reference asset does not match the run benchmark.')
    if observation.quantity!=contract['quantity'] or native.quantity!=contract['quantity']:
        raise ValueError('Observation quantity differs from the pinned asset or captured native table.')
    if native.coordinate!=contract['native_coordinate']:
        raise ValueError('Captured native coordinate differs from the pinned comparison contract.')
    if observation.reference_zone not in contract['zones']:
        raise ValueError('Reference zone differs from the pinned asset contract.')
    return contract


def compare_reference(request_path, output):
    request_path=Path(request_path).absolute()
    request=ReferenceComparisonRequest.model_validate(read_json(request_path))
    benchmark_root=local(request_path.parent,request.benchmark_capture)
    run_root=local(request_path.parent,request.run_capture)
    run,run_receipt=read_run(run_root);definition=verify_benchmark(benchmark_root,run.benchmark)
    review=review_run(run_root)
    if review['exported_evidence_checks']!='passed':
        raise ValueError('Reference comparison requires passed exported numerical evidence.')
    assets={item['path']:item for item in definition['assets']}
    staged=[];reports=[]
    for observation in request.observations:
        asset=assets.get(observation.reference_asset)
        if asset is None: raise ValueError('Observation selected an asset outside the captured benchmark.')
        native_declaration=run.comparison_tables.get(observation.native_table)
        if native_declaration is None:
            raise ValueError('Observation selected a table outside the captured run: '+observation.name)
        contract=_validate_observation(run.benchmark,observation,asset,native_declaration)
        native_relative=native_declaration.path
        native=local(run_root,native_relative)
        reference=local(benchmark_root,'references/'+observation.reference_asset)
        native_bytes=_bounded_bytes(native);reference_bytes=_bounded_bytes(reference)
        native_hash=hashlib.sha256(native_bytes).hexdigest()
        reference_hash=hashlib.sha256(reference_bytes).hexdigest()
        if native_hash!=run_receipt['artifacts'][native_relative]:
            raise ValueError('Captured native comparison bytes changed after run verification.')
        if reference_hash!=asset['sha256']:
            raise ValueError('Captured reference bytes differ from the catalog pin.')
        native_rows=_native_rows(native_bytes);reference_rows=_reference_rows(reference_bytes,observation,contract)
        if native_rows[0][0]<reference_rows[0][0] or native_rows[-1][0]>reference_rows[-1][0]:
            raise ValueError('Native coordinates extend outside the pinned reference range.')
        coverage=(native_rows[-1][0]-native_rows[0][0])/(reference_rows[-1][0]-reference_rows[0][0])
        if coverage<observation.minimum_reference_coordinate_coverage:
            raise ValueError('Native coordinate coverage is below the declared reference-curve minimum.')
        evaluated=[row for row in reference_rows if native_rows[0][0]<=row[0]<=native_rows[-1][0]]
        if len(evaluated)<3:
            raise ValueError('Native curve supports fewer than three pinned reference coordinates.')
        errors=[]
        for coordinate,reference_value in evaluated:
            native_value=_interpolate(native_rows,coordinate);errors.append(native_value-reference_value)
        maximum=max(abs(value) for value in errors)
        normalized=math.sqrt(sum(value*value for value in errors)/len(errors))/observation.normalization_scale
        if not math.isfinite(maximum) or not math.isfinite(normalized): raise ValueError('Comparison arithmetic is nonfinite.')
        passed=maximum<=observation.maximum_absolute_error and normalized<=observation.maximum_normalized_rmse
        reports.append({'name':observation.name,'quantity':observation.quantity,
            'native_coordinate':native_declaration.coordinate,'reference_coordinate':contract['reference_coordinate'],
            'station_eta':native_declaration.station_eta,'station_x_over_l':native_declaration.station_x_over_l,
            'station_x_grid_m':contract.get('station_x_grid_m'),
            'station_reference_length_m':native_declaration.station_reference_length_m,
            'extraction_identity':native_declaration.extraction_identity,
            'reference_coordinate_column':contract['coordinate_column'],
            'reference_value_column':contract['value_column'],
            'surface_side':native_declaration.surface_side,
            'reference_coordinate_coverage':coverage,
            'minimum_reference_coordinate_coverage':observation.minimum_reference_coordinate_coverage,
            'samples':len(evaluated),'evaluation_grid':'pinned_reference_coordinates',
            'maximum_absolute_error':maximum,
            'normalized_rmse':normalized,'normalization_scale':observation.normalization_scale,
            'maximum_absolute_error_limit':observation.maximum_absolute_error,
            'maximum_normalized_rmse_limit':observation.maximum_normalized_rmse,'passed':passed})
        staged.append((observation.name,native_bytes,reference_bytes,native_hash,reference_hash))
    root=fresh(output);(root/'native').mkdir();(root/'reference').mkdir()
    for name,native_bytes,reference_bytes,native_hash,reference_hash in staged:
        native_target=root/'native'/(name+'.csv');reference_target=root/'reference'/(name+'.dat')
        native_target.write_bytes(native_bytes);reference_target.write_bytes(reference_bytes)
        if digest(native_target)!=native_hash or digest(reference_target)!=reference_hash:
            raise ValueError('Staged comparison bytes differ from the evaluated immutable bytes.')
    write_json(root/'run-review.json',review)
    report={'format':'whisper-reference-comparison-report','schema_version':'1.0',
        'benchmark':run.benchmark,'reference_kind':definition['reference_kind'],
        'run_receipt_sha256':digest(run_root/'receipt.json'),'run_review_sha256':digest(root/'run-review.json'),
        'benchmark_receipt_sha256':digest(benchmark_root/'receipt.json'),
        'comparison_checks':'passed' if all(item['passed'] for item in reports) else 'failed',
        'observations':reports,'reference_notes':definition['notes'],
        'replay':{'status':'requires_source_run_and_benchmark','dependencies_embedded':False,
                  'source_run':request.run_capture,'source_benchmark':request.benchmark_capture,
                  'note':'The seal is tamper-evident; recomputing the passed evidence gate requires the retained sealed sources.'},
        'physical_validation':'not_assessed'}
    write_json(root/'request.json',request.model_dump(mode='json'));write_json(root/'report.json',report)
    seal(root,'reference-comparison');return report
