"""Pre-merge source geometry validity; raw overlaps must not be masked by polygon union."""
from copy import deepcopy
from itertools import combinations
from shapely.geometry import mapping,Polygon
from shapely.ops import unary_union
from .geometry_rules import geometry,require
from .frozen import digest
from .spatial_validity import configuration


def inspect(raw,source_ids,coordinates,config=None):
    cfg=configuration(config,coordinates);tau=cfg['area_tolerance']
    require(len(raw)==len(source_ids),'Source ID count does not match raw geometry count')
    polys=[geometry(g,empty=True,allow_self_intersection=True) for g in raw]
    invalid=any(not p.is_valid for p in polys);overlaps=[]
    if not invalid:
        for i,j in combinations(range(len(polys)),2):
            inter=polys[i].intersection(polys[j])
            if inter.area>tau:overlaps.append(dict(source_room_ids=[source_ids[i],source_ids[j]],area=inter.area,geometry=mapping(inter)))
    reason='self_intersection' if invalid else 'overlapping_composite_parts' if overlaps else 'empty_composite_parts' if len(polys)>1 and any(p.is_empty for p in polys) else 'empty_generated_unit' if all(p.is_empty for p in polys) else None
    occupied=None if invalid else unary_union(polys)
    report=dict(schema='source_integrity/1.0',source_room_ids=list(source_ids),invalid_reason=reason,
                original_area_sum=None if invalid else sum(p.area for p in polys),overlaps=overlaps,
                occupancy_geometry=None if occupied is None else mapping(occupied),config_id=digest(cfg),area_tolerance=tau)
    report['report_id']=digest(report)
    return (None if reason else occupied),report


def validate_units(units,coordinates,config=None):
    for u in units:
        from .numerical_components import validate as validate_numerical
        validate_numerical(u)
        raw=u.get('raw_geometry') or [u.get('geometry')]
        ids=u.get('source_room_ids') or [u['id']]
        if len(raw)>1 or u.get('source_integrity'):
            _,report=inspect(raw,ids,coordinates,config)
            require(not report['invalid_reason'] or u.get('invalid_reason')==report['invalid_reason'],
                    'Source geometry conflict or empty instance was not preserved; create a new preprocessing version with the original matching_id')
            if u.get('source_integrity'):
                require(digest(u['source_integrity'])==digest(report),'Source integrity evidence or tolerance does not match the frozen configuration')
