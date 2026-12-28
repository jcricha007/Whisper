"""Sealed grid/domain observations from completed imported campaigns."""
import math
from pathlib import Path

from pydantic import Field

from whisper.models import StrictModel
from whisper.service import write_json
from .campaign import campaign_status
from .capture import digest, fresh, local, read_json, read_run, seal
from .review import review_run


class ComparisonRequest(StrictModel):
    campaign: str
    baseline: str = Field(min_length=1)
    maximum_relative_domain_qoi_change: float = Field(default=.005,gt=0,lt=1)
    maximum_absolute_domain_qoi_change_near_zero: float | None = Field(default=None,gt=0)


def compare_campaign(request_path,output):
    request_path=Path(request_path).absolute()
    request=ComparisonRequest.model_validate(read_json(request_path))
    campaign=local(request_path.parent,request.campaign)
    state=campaign_status(campaign)
    if state['status']!='complete' or any(case['status']!='passed' for case in state['cases']):
        statuses=', '.join(case['name']+'='+case['status'] for case in state['cases'])
        raise ValueError('Comparison requires a complete campaign with every declared case passed: '+statuses)
    passed=[case for case in state['cases'] if case['status']=='passed']
    if len(passed)<2: raise ValueError('Comparison requires at least two passed campaign cases.')
    if request.baseline not in {case['name'] for case in passed}:
        raise ValueError('Comparison baseline is not a passed campaign case.')
    records=[]
    for case in passed:
        attempt=local(campaign,case['latest_attempt'])
        capture=attempt/'capture';run,_=read_run(capture);review=review_run(capture)
        records.append({'name':case['name'],'run':run,'review':review,
                        'run_receipt_sha256':digest(capture/'receipt.json'),
                        'review_sha256':digest(attempt/'review.json')})
    base=next(row for row in records if row['name']==request.baseline)
    def invariant(run):
        # Match the qualification study admission contract: a grid family may
        # describe each level differently, but its family and refined axes are
        # part of the declared numerical problem and must remain identical.
        return run.model_dump(exclude={'files','domain_bounds_m','producer','export_method','refinement_description'})
    observations=[]
    for row in records:
        if row is base: continue
        same_domain=row['run'].domain_bounds_m==base['run'].domain_bounds_m
        kind='grid_resolution' if same_domain else 'domain_sensitivity'
        compatible=(invariant(row['run'])==invariant(base['run'])
                    and row['review']['geometry_sha256']==base['review']['geometry_sha256'])
        if not same_domain:
            compatible = compatible and all(getattr(row['run'],name)==getattr(base['run'],name)
                for name in ('refinement_family','refinement_description','refined_axes'))
        q0=base['review']['iterations']['qoi_mean'];q1=row['review']['iterations']['qoi_mean']
        absolute=abs(q1-q0);near_zero=abs(q0)<=1e-12
        relative=None if near_zero else absolute/abs(q0)
        if not math.isfinite(absolute) or (relative is not None and not math.isfinite(relative)):
            raise ValueError('Campaign comparison arithmetic overflowed finite evidence.')
        valid=(compatible and row['review']['mesh_sha256']!=base['review']['mesh_sha256']
               and (row['review']['mesh']['cells']!=base['review']['mesh']['cells'] if same_domain else True))
        if same_domain:
            domain_gate=None;basis='not_applicable_grid_resolution'
        elif near_zero:
            threshold=request.maximum_absolute_domain_qoi_change_near_zero
            domain_gate=None if threshold is None else absolute<=threshold
            basis='absolute_qoi_change_near_zero' if threshold is not None else 'absolute_qoi_change_unqualified'
        else:
            domain_gate=relative<=request.maximum_relative_domain_qoi_change;basis='relative_qoi_change'
        observations.append({'case':row['name'],'kind':kind,'compatible_declared_problem':compatible,
                             'distinct_mesh':row['review']['mesh_sha256']!=base['review']['mesh_sha256'],
                             'baseline_cells':base['review']['mesh']['cells'],'case_cells':row['review']['mesh']['cells'],
                             'baseline_domain_bounds_m':list(base['run'].domain_bounds_m),
                             'case_domain_bounds_m':list(row['run'].domain_bounds_m),
                             'baseline_qoi':q0,'case_qoi':q1,'absolute_qoi_change':absolute,
                             'relative_qoi_change':relative,'qoi_change_basis':basis,
                             'qoi_declaration':base['run'].qoi,'relative_qoi_baseline_floor':1e-12,
                             'maximum_relative_domain_qoi_change':request.maximum_relative_domain_qoi_change if not same_domain else None,
                             'maximum_absolute_domain_qoi_change_near_zero':request.maximum_absolute_domain_qoi_change_near_zero if not same_domain else None,
                             'domain_sensitivity_gate':domain_gate,'observation_valid':valid})
    grid=[base]+[row for row in records if row is not base and row['run'].domain_bounds_m==base['run'].domain_bounds_m]
    distinct_cells=sorted({row['review']['mesh']['cells'] for row in grid})
    distinct_meshes={row['review']['mesh_sha256'] for row in grid}
    grid_observations=[row for row in observations if row['kind']=='grid_resolution']
    three_grid_ready=(len(grid)>=3 and len(distinct_cells)>=3
                      and len(distinct_meshes)==len(grid)
                      and len(grid_observations)>=2 and all(row['observation_valid'] for row in grid_observations))
    passed_checks=all(row['observation_valid'] and
                      (row['kind']=='grid_resolution' or row['domain_sensitivity_gate'] is True)
                      for row in observations)
    report={'format':'whisper-campaign-comparison','schema_version':'1.0','baseline':request.baseline,
            'benchmark':state['benchmark'],'comparison_checks':'passed' if passed_checks else 'failed',
            'observations':observations,
            'grid_uncertainty':{'status':'requires_three_grid_study' if three_grid_ready else 'not_estimable_from_available_grid_cases',
                                'same_domain_distinct_cell_counts':distinct_cells,
                                'all_same_domain_meshes_distinct':len(distinct_meshes)==len(grid),
                                'pairwise_difference_is_uncertainty':False,
                                'route':'Use qualification study for admitted pyGCS analysis.'},
            'source_evidence':[{'case':row['name'],'run_receipt_sha256':row['run_receipt_sha256'],
                                'review_sha256':row['review_sha256']} for row in records],
            'replay':{'status':'requires_source_campaign','dependencies_embedded':False,
                      'source_campaign':request.campaign,
                      'note':'This seal detects report tampering; replay requires the separately retained sealed campaign.'},
            'reference_comparison':'not_assessed','physical_validation':'not_assessed'}
    root=fresh(output);write_json(root/'request.json',request.model_dump(mode='json'))
    write_json(root/'report.json',report);seal(root,'campaign-comparison')
    return report
