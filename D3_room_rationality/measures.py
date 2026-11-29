"""Evaluate room functional area adequacy and clear width coverage on frozen geometry."""
import math
from itertools import combinations
import numpy as np
import shapely
from shapely import affinity
from preprocessing.geometry_rules import require
from preprocessing.numerical_components import physical_geometry


def area_parts(unit, factor):
    """Evaluate annotated composite partitions by their areas; unpartitioned shared functions draw from one shared area budget."""
    from .room_rules import functions, AREA_M2, AREA_CAP
    physical = physical_geometry(unit)
    groups = functions(unit)
    regions = [r for r in unit.get('subordinate_regions', []) if r.get('role') == 'functional_partition']
    if not regions:
        return [(groups, physical.area * factor**2)]
    polygons = []
    areas = {}
    for region in regions:
        require(region.get('basis') and region.get('functions'), 'Functional partition is missing basis or functions')
        roles = functions(region)
        require(roles <= groups, 'Functional partition functions exceed the declared evaluation unit')
        geom = shapely.geometry.shape(region['geometry'])
        require(geom.is_valid and not geom.is_empty and geom.area > 0, 'Functional partition is not a valid positive-area polygon')
        require(geom.difference(physical).area * factor**2 <= 1e-10, 'Functional partition extends outside the net room geometry')
        require(all(geom.intersection(g).area * factor**2 <= 1e-10 for g in polygons), 'Functional partitions overlap in area')
        polygons.append(geom)
        key = frozenset(roles)
        areas[key] = areas.get(key, 0.) + geom.area * factor**2
    needed = groups & (AREA_M2.keys() | AREA_CAP.keys())
    require(needed <= set().union(*areas), 'Functional partitions do not cover all evaluated functions')
    return list(areas.items())


def area_adequacy(unit, required_m2, factor, *, parts=None, maxima=None):
    from .room_rules import AREA_CAP, AREA_M2
    if unit['invalid_reason']:
        return dict(score=0., status='complete', reason=unit['invalid_reason'])
    if parts is None:
        parts = area_parts(unit, factor) if 'functions' in unit else [(set(), physical_geometry(unit).area * factor**2)]
    maxima = maxima or {}
    checks = []
    roles=set().union(*(g for g,_ in parts))
    required=sorted(roles & AREA_M2.keys())
    if len(parts)==1:
        minimums=[(required,parts[0][1],required_m2)] if required_m2 is not None else []
    else:
        # Total partition area available to every function subset must cover its combined minimum; shared partitions are counted once per check.
        minimums=[]
        for size in range(1,len(required)+1):
            for subset in combinations(required,size):
                available=sum(area for labels,area in parts if labels.intersection(subset))
                minimums.append((subset,available,sum(AREA_M2[g] for g in subset)))
    for subset,area,minimum in minimums:
        checks.append(dict(kind='minimum',functions=list(subset),area_m2=area,limit_m2=minimum,
                           passed=area>=minimum or math.isclose(area,minimum,abs_tol=1e-9,rel_tol=1e-12)))
    for role in sorted(roles & AREA_CAP.keys()):
        target=AREA_CAP[role]
        if target in maxima:
            area=sum(value for labels,value in parts if role in labels)
            limit,source_id=maxima[target]
            checks.append(dict(kind='maximum',function=role,area_m2=area,reference_function=target,
                               reference_id=source_id,limit_m2=limit,
                               passed=area<=limit or math.isclose(area,limit,abs_tol=1e-9,rel_tol=1e-12)))
    require(checks, 'No applicable area checks for unit')
    passed = all(c['passed'] for c in checks)
    return dict(score=float(passed),status='complete',area_m2=physical_geometry(unit).area * factor**2,
                required_area_m2=required_m2,meets_requirement=passed,checks=checks)


def window_sum(mask, k):
    acc=np.pad(mask.astype(np.int64),((1,0),(1,0))).cumsum(0).cumsum(1)
    return acc[k:,k:]-acc[:-k,k:]-acc[k:,:-k]+acc[:-k,:-k]


def square_opening(mask,k,prefix=None):
    """Union of all valid k x k squares using a top-left origin without even/odd kernel center bias."""
    if k>min(mask.shape): return np.zeros_like(mask,dtype=bool)
    count=window_sum(mask,k) if prefix is None else prefix[k:,k:]-prefix[:-k,k:]-prefix[k:,:-k]+prefix[:-k,:-k]
    legal=count==k*k
    return window_sum(np.pad(legal,((k-1,k-1),(k-1,k-1))),k)>0


def width_coverage(unit, axis, reference, config, *, unit_to_m=1.):
    """The axis parameter is retained for interface compatibility; probe orientations are unrestricted."""
    if unit['invalid_reason']: return dict(score=0.,status='complete',reason=unit['invalid_reason']),None
    from .free_width import evaluate
    return evaluate(physical_geometry(unit),reference,config,unit_to_m=unit_to_m)
