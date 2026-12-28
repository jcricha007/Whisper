"""Bounded evidence for declared single-block structured wall grids."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Literal

from pydantic import Field

from whisper.models import StrictModel
from whisper.service import write_json
from .capture import fresh, local, read_json, seal

MAX_BYTES = 32 * 1024**2
MAX_POINTS = 2_000_000
TMR_35_SHA='41c409f49afca8affaafd4a0a49c6ba934eca9007da502fe0c20afbd091500b0'
KNOWN={TMR_35_SHA:{'source':'NASA TMR 2-D zero-pressure-gradient flat-plate structured grid',
                   'source_commit':'20a39f549dbff988a6accc421ac84dafc4487695',
                   'wall_name':'viscous_solid','wall_row':0,'wall_start_node':6,
                   'wall_stop_node':35,'normal_step':1,'i_nodes':35,'j_nodes':25}}

# Additional reviewed levels in the same nested family, and the deterministic
# medium-grid extension that appends two rows outside the original domain.
for _digest, _ni, _nj, _start in [
    ('18c1d1c82cf91bdad89b2c2963129fc992fcd8b98fda4b3e79b7397ee52ba223', 69, 49, 12),
    ('55ae965f2151e5644e3c7c1b6fecea7ce0a16cf4c34eae6997f27683a4e2ac44', 137, 97, 24),
    ('b2ca99c004f72106a711768970869c6b372673940f9e935643739878df89e4d0', 69, 51, 12),
]:
    KNOWN[_digest] = dict(KNOWN[TMR_35_SHA], i_nodes=_ni, j_nodes=_nj,
                          wall_start_node=_start, wall_stop_node=_ni)
    if _nj == 51:
        KNOWN[_digest]['source'] = 'WHISPER outer-row extension of the pinned TMR medium grid'

# Deterministic WHISPER wall-focused derivatives. Original TMR bytes remain separate.
for _digest, _ni, _nj, _start in [
    ('ced8333857e4b32e8178b7cfa63a7e929727cebe856ed13e493e81b6f52ad514', 35, 25, 6),
    ('87b7ff2a01b9af68b4f808d8dead88bdf6c5159e3ff86fae57b3df13e95d0ce6', 69, 49, 12),
    ('173b6bcab211b65fe15583606f23bf9e9aad94fa2dab07c5d20cb9e85643c521', 137, 97, 24),
    ('ece3c02d72e05d2bb055db21955290e5de95da7a5c9d98fb46c706a2a0ab7bf9', 69, 51, 12),
]:
    KNOWN[_digest] = dict(KNOWN[TMR_35_SHA], i_nodes=_ni, j_nodes=_nj, wall_start_node=_start,
                          wall_stop_node=_ni, source='WHISPER wall-focused derivative of pinned TMR grid')



class StructuredWallRequest(StrictModel):
    grid: str = Field(min_length=1)
    expected_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')
    source: str = Field(min_length=1)
    source_commit: str = Field(min_length=1)
    length_unit: str = Field(pattern=r'^m$')
    wall_name: str = Field(min_length=1)
    wall_row: int = Field(ge=0, strict=True)
    wall_start_node: int = Field(ge=0, strict=True)
    wall_stop_node: int = Field(gt=0, strict=True)
    normal_step: Literal[-1, 1]


def _parse_grid(raw):
    try:
        tokens = raw.decode('ascii').split()
    except UnicodeDecodeError as exc:
        raise ValueError('Structured PLOT3D evidence must be ASCII.') from exc
    if len(tokens) < 3:
        raise ValueError('Truncated structured PLOT3D grid.')
    try:
        blocks, ni, nj = map(int, tokens[:3])
    except ValueError as exc:
        raise ValueError('Invalid structured PLOT3D header.') from exc
    if blocks != 1 or ni < 2 or nj < 2 or ni*nj > MAX_POINTS:
        raise ValueError('Only one bounded 2-D structured block is admitted.')
    if len(tokens) != 3 + 2*ni*nj:
        raise ValueError('Structured PLOT3D coordinate count does not match its dimensions.')
    try:
        values = [float(value) for value in tokens[3:]]
    except ValueError as exc:
        raise ValueError('Invalid structured PLOT3D coordinate.') from exc
    if not all(math.isfinite(value) for value in values):
        raise ValueError('Nonfinite structured PLOT3D coordinate.')
    size = ni*nj
    x, y = values[:size], values[size:]
    points = [[(x[j*ni+i], y[j*ni+i]) for i in range(ni)] for j in range(nj)]
    return ni, nj, points


def _area(cell):
    return .5*sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(cell,cell[1:]+cell[:1]))


def audit_structured_wall(request_path, output):
    request_path=Path(request_path).absolute()
    request=StructuredWallRequest.model_validate(read_json(request_path))
    grid=local(request_path.parent,request.grid)
    if not grid.is_file() or grid.stat().st_size > MAX_BYTES:
        raise ValueError('Missing or oversized structured grid.')
    with grid.open('rb') as stream:
        raw=stream.read(MAX_BYTES+1)
    if len(raw)>MAX_BYTES or hashlib.sha256(raw).hexdigest()!=request.expected_sha256:
        raise ValueError('Structured grid SHA-256 does not match the declared source.')
    ni,nj,points=_parse_grid(raw)
    if (request.wall_row >= nj or request.wall_stop_node > ni
            or request.wall_start_node >= request.wall_stop_node-1
            or (request.wall_row,request.normal_step) not in {(0,1),(nj-1,-1)}):
        raise ValueError('Wall index mapping lies outside the structured block.')
    known=KNOWN.get(request.expected_sha256)
    declared={name:getattr(request,name) for name in
              ('source','source_commit','wall_name','wall_row','wall_start_node','wall_stop_node','normal_step')}
    if known is not None and declared!={name:known[name] for name in declared}:
        raise ValueError('Known catalog grid mapping/provenance differs from its pinned definition.')
    if known is not None and (ni,nj)!=(known['i_nodes'],known['j_nodes']):
        raise ValueError('Known catalog grid dimensions differ from its pinned definition.')
    areas=[]
    for j in range(nj-1):
        for i in range(ni-1):
            cell=[points[j][i],points[j][i+1],points[j+1][i+1],points[j+1][i]]
            area=_area(cell)
            if not math.isfinite(area) or area == 0:
                raise ValueError('Structured grid contains a folded or degenerate cell.')
            turns=[]
            for index in range(4):
                a,b,c=cell[index],cell[(index+1)%4],cell[(index+2)%4]
                turns.append((b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0]))
            if any(turn==0 or math.copysign(1,turn)!=math.copysign(1,turns[0]) for turn in turns):
                raise ValueError('Structured grid contains a concave, crossed or locally folded cell.')
            areas.append(area)
    sign=math.copysign(1,areas[0])
    if any(math.copysign(1,area)!=sign for area in areas):
        raise ValueError('Structured grid cell orientation changes within the block.')
    j=request.wall_row; other=j+request.normal_step
    rows=[]
    for i in range(request.wall_start_node,request.wall_stop_node-1):
        a,b=points[j][i],points[j][i+1]
        ao,bo=points[other][i],points[other][i+1]
        wall_length=math.dist(a,b)
        spacing=(math.dist(a,ao)+math.dist(b,bo))/2
        if wall_length<=0 or spacing<=0:
            raise ValueError('Structured wall face or first off-wall spacing is nonpositive.')
        rows.append({'wall_face_index':i-request.wall_start_node,'node_start':i,'node_stop':i+1,
                     'wall_length_m':wall_length,'first_off_wall_node_spacing_m':spacing})
    report={'format':'whisper-structured-wall-evidence','schema_version':'1.0',
            'status':'construction_evidence','source':request.source,'source_commit':request.source_commit,
            'provenance':'catalog_bound' if known is not None else 'operator_declared_unverified',
            'grid_sha256':request.expected_sha256,'dimensions':{'i_nodes':ni,'j_nodes':nj},
            'wall':{'name':request.wall_name,'row':j,'start_node':request.wall_start_node,
                    'stop_node':request.wall_stop_node,'normal_step':request.normal_step,'faces':len(rows)},
            'topology':{'kind':'single_block_structured_rows','wall_normal_cell_rows_to_opposite_boundary':nj-1,
                        'minimum_absolute_cell_area_m2':min(abs(area) for area in areas),
                        'orientation':'consistent','global_nonoverlap':'not_assessed'},
            'first_off_wall_node_spacing_m':{'minimum':min(row['first_off_wall_node_spacing_m'] for row in rows),
                                             'maximum':max(row['first_off_wall_node_spacing_m'] for row in rows)},
            'wall_faces':rows,
            'applicability':{'prismatic_layers':'not_applicable',
                             'reason':'Structured rows extend to the opposite boundary and are not surviving mesher prism layers.',
                             'physical_wall_resolution':'Requires solver-native yPlus and a documented first-cell convention.',
                             'mesh_validity':'Local cell orientation and wall construction only; global overlap is not assessed.'},
            'physical_validation':'not_assessed'}
    output=Path(output).absolute()
    root=fresh(local(output.parent,output.name))
    (root/'native').mkdir()
    with grid.open('rb') as stream:
        current=stream.read(MAX_BYTES+1)
    if current!=raw:
        raise ValueError('Structured grid changed during audit.')
    (root/'native'/grid.name).write_bytes(raw)
    write_json(root/'request.json',request.model_dump(mode='json'))
    write_json(root/'structured_wall.json',report)
    seal(root,'structured-wall-evidence')
    return report
