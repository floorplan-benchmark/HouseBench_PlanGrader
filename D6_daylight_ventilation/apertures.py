"""Shared aperture geometry for O1 and O2; glazed area and openable area are distinct physical quantities."""
import math
from shapely.geometry import Polygon,box,shape
from shapely.ops import unary_union
from preprocessing.geometry_rules import require,finite

def dimensions(source,construction,planar_width_m=None):
    window=source['kind']=='window'
    sill=construction['window_sill_m'] if window else 0.
    head=construction['window_head_m'] if window else construction['door_height_m']
    actual='sill_m' in source or 'head_m' in source
    if actual:
        require(all(k in source for k in ['sill_m','head_m','vertical_basis']),'Explicit vertical aperture bounds must provide sill_m, head_m, and vertical_basis together')
        sill,head=source['sill_m'],source['head_m']
    require(finite(sill) and finite(head) and 0<=sill<head<=construction['room_height_m'],'Invalid vertical aperture bounds or head_m exceeds declared reference room_height_m')
    fraction=source.get('opening_fraction')
    basis='provided_opening_fraction' if fraction is not None else 'shared_reference_fully_openable'
    if 'effective_openable_area_m2' in source:
        require(source.get('openable_area_basis') and source.get('segment'),'Measured effective_openable_area_m2 requires openable_area_basis and planar segment')
        width=math.dist(*source['segment']) if planar_width_m is None else planar_width_m
        require(finite(width) and width>=0,'Actual clear planar opening length must be non-negative and finite')
        gross=width*(head-sill)
        area=source['effective_openable_area_m2'];require(finite(area) and 0<=area<=gross+1e-8,'effective_openable_area_m2 cannot exceed gross vertical opening area')
        f=area/gross if gross else 0.
        require(fraction is None or abs(fraction-f)<1e-8,'opening_fraction conflicts with effective_openable_area_m2')
        fraction=f;basis='provided_effective_openable_area'
    if source.get('operability')=='fixed' or source.get('role')=='entry':
        if source.get('operability')=='fixed':require(fraction in {None,0},'Fixed window cannot declare a positive openable area or fraction')
        fraction=0.;basis='fixed_or_closed_entry'
    elif fraction is None:fraction=1.
    require(finite(fraction) and 0<=fraction<=1,'Invalid opening_fraction')
    return dict(sill_m=float(sill),head_m=float(head),height_m=float(head-sill),opening_fraction=float(fraction),
        vertical_basis=source['vertical_basis'] if actual else construction['reference_window_basis'],
        vertical_source='provided' if actual else 'shared_reference',opening_area_basis=basis)


def optical(row):
    return row.get('status')=='valid' and 'O1' not in row.get('ignored_for',[]) and not row.get('ignored_by_scenario') and (
        row['kind']=='open_passage' or row.get('glazed') is not False and (row['kind']=='window' or row.get('glazed') is True))


def ventilating(row):
    return (row.get('status')=='valid' and 'O2' not in row.get('ignored_for',[]) and row.get('role')!='entry'
        and not row.get('ignored_by_scenario') and row.get('operability')!='fixed' and row.get('opening_fraction',1)!=0
        and not row.get('optical_extent_unknown') and not row.get('invalid_host_unit_ids')
        and not (row['kind']=='door' and row.get('zone_b')=='OUTSIDE' and row.get('source_role')=='interior' and not row.get('external_via_open_balcony')))


def effective_supply_rows(row):
    """Derived supply-accounting projection; original opening records, cuts, and axes remain intact in geometry_model."""
    if row.get('supply_projection_only'):return [row]
    excluded=row.get('supply_exclusions',[])
    if not excluded:return [row]
    a,b=row['segment'];length=math.dist(a,b)
    if length<=1e-10:return []
    intervals=[]
    for item in excluded:
        require(item.get('rule')=='closed_opaque_entry_window_overlap_exclusion/1.0'
                and item.get('original_geometry_preserved') is True,'Unsupported supply exclusion basis')
        lo,hi=item['interval_m']
        require(finite(lo) and finite(hi) and 0<=lo<hi<=length+1e-7,'Supply exclusion interval out of bounds')
        intervals.append((max(0.,lo),min(length,hi)))
    merged=[]
    for lo,hi in sorted(intervals):
        if merged and lo<=merged[-1][1]+1e-10:merged[-1]=(merged[-1][0],max(hi,merged[-1][1]))
        else:merged.append((lo,hi))
    kept=[];start=0.
    for lo,hi in merged:
        if lo-start>1e-10:kept.append((start,lo))
        start=max(start,hi)
    if length-start>1e-10:kept.append((start,length))
    def point(t):return [a[0]+(b[0]-a[0])*t/length,a[1]+(b[1]-a[1])*t/length]
    return [dict(row,segment=[point(lo),point(hi)],length_m=hi-lo,
                 supply_interval_m=[lo,hi],supply_projection_only=True) for lo,hi in kept]


def area(rows,ventilation=False):
    """Count each coplanar (t, z) rectangle at most once; duplicate records, fragments, and differing heights preserve exact area."""
    planes={};total=0.
    for r in (part for source in rows for part in effective_supply_rows(source)):
        a,b=r['segment'];dx,dy=b[0]-a[0],b[1]-a[1];length=math.hypot(dx,dy)
        if length<=1e-10:continue
        ux,uy=dx/length,dy/length
        if ux< -1e-12 or abs(ux)<=1e-12 and uy<0:ux,uy=-ux,-uy
        key=tuple(round(x,8) for x in [ux,uy,-uy*a[0]+ux*a[1]])
        lo,hi=sorted(ux*p[0]+uy*p[1] for p in [a,b])
        polygon=box(lo,r['sill_m'],hi,r['head_m']);fraction=r.get('opening_fraction',1.) if ventilation else 1.
        require(fraction is not None,'Opening operability is unknown; area cannot be guessed')
        previous=planes.setdefault(key,[])
        for other,f in previous:
            require(abs(f-fraction)<=1e-9 or polygon.intersection(other).area<=1e-10,'Overlapping openings have conflicting openable fractions')
        unique=polygon.difference(unary_union([p for p,_ in previous]))
        total+=unique.area*fraction;previous.append((polygon,fraction))
    return float(total)


def interfaces(model,uid,predicate,zone_ids=None):
    owners={z['id']:z['unit_id'] for z in model['zones']}
    units={u['id']:u for u in model['units']};direct=[];balconies={}
    for o in (part for source in model['openings'] for part in effective_supply_rows(source)):
        if not predicate(o):continue
        if zone_ids is not None and not {o.get('zone_a'),o.get('zone_b')}&set(zone_ids):continue
        ids={owners.get(o.get('zone_a')),owners.get(o.get('zone_b'))}
        if uid not in ids:continue
        if o.get('zone_b')=='OUTSIDE':
            direct.append(o)
            for bid in o.get('open_balcony_unit_ids',[]):balconies.setdefault(bid,[]).append(o)
        else:
            for other in ids-{uid,None}:
                if units[other]['status']=='valid' and units[other].get('layout_eligible',True) and units[other].get('functions',[])==['Balcony']:
                    balconies.setdefault(other,[]).append(o)
    return direct,balconies


def direct_daylight(model,uid):
    unit=next(u for u in model['units'] if u['id']==uid);rows=[];ids=[];via=[]
    for zid in unit['zone_ids']:
        direct,balconies=interfaces(model,uid,optical,[zid]);present=bool(direct);ids.extend(o['id'] for o in direct)
        for bid,inner in balconies.items():
            outer,_=interfaces(model,bid,optical)
            if outer:present=True;via.append(bid);ids.extend(o['id'] for o in inner+outer)
        rows.append(dict(zone_id=zid,present=present))
    return dict(present=bool(rows) and all(r['present'] for r in rows),opening_ids=sorted(set(ids)),via_balcony_ids=sorted(set(via)),components=rows)


def net_area(model,uid):
    unit=next(u for u in model['units'] if u['id']==uid)
    # Use submitted net room geometry so cabinet or walkable reductions never shrink code requirements; real structural columns belong in source net geometry.
    if unit.get('geometry'):
        g=shape(unit.get('physical_geometry',unit['geometry']))
        return float(g.area) if g.is_valid else 0.
    return sum(shape(z['geometry']).area for z in model['zones'] if z['unit_id']==uid)
