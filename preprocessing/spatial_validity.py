"""Same-floor independent room spatial validity: preserve original geometry and check once for reuse across dimensions."""
from itertools import combinations
from copy import deepcopy
import math
from shapely.geometry import mapping
from shapely.ops import unary_union
from shapely.errors import GEOSException
from .geometry_rules import require,finite,geometry
from .frozen import digest
from .occupancy import from_raw,RULE

VERSION='spatial_validity/1.2'
DEVELOPMENT_CONFIG=dict(schema='spatial_validity_config/1.0',area_tolerance=1e-10,area_unit='m^2',
    release_status='development',basis='existing_project_float_area_noise_only_not_allowed_encroachment',
    coordinate_precision_note='No allowance for pixel size or model-specific quantization; benchmark calibration pending.')


def configuration(config,coordinates):
    result=deepcopy(DEVELOPMENT_CONFIG if config is None else config)
    require(result.get('schema')=='spatial_validity_config/1.0','Unsupported spatial_validity_config schema')
    require(finite(result.get('area_tolerance')) and result['area_tolerance']>=0,'area_tolerance must be a finite non-negative number')
    require(result.get('area_unit')==coordinates['unit']+'^2','area_unit must match squared coordinate unit')
    require(result.get('basis') and result.get('coordinate_precision_note'),'area_tolerance basis and coordinate_precision_note are required')
    require(result.get('release_status') in {'development','reviewed'},'Invalid release_status in spatial validity configuration')
    if result['release_status']=='reviewed':require(result.get('review_record'),'Reviewed validity tolerances require a review_record')
    return result


def scope_metadata(units,coordinates,context):
    """Preserve unknown status when declarations are missing; never infer floor or parent-child relations from room size or name."""
    if context is None:return {},'missing_spatial_context'
    require(context.get('schema')=='spatial_context/1.0','Unsupported spatial_context schema')
    require(context.get('coordinates')==coordinates,'spatial_context coordinates/scale do not match input')
    require(context.get('representation')=='independent_room_interiors' and context.get('basis'),
            'Independent room interior semantics must be verified by the adapter rather than inferred from area_basis labels')
    declared=context.get('rooms',{});ids={u['id'] for u in units}
    require(isinstance(declared,dict) and set(declared)<=ids,'spatial_context references an unknown room')
    result={}
    for u in units:
        spec=declared.get(u['id'],{});floor=spec.get('floor_id',context.get('single_floor_id'))
        require(floor is None or isinstance(floor,str) and floor,'Invalid floor_id')
        parent=spec.get('parent_id')
        if parent is not None:
            require(parent in ids and parent!=u['id'] and spec.get('relationship')=='functional_subregion'
                    and spec.get('basis'),'Parent-child relationship requires explicit functional_subregion relationship and basis')
        result[u['id']]=dict(floor_id=floor,parent_id=parent)
    for uid in result:
        visited={uid};node=uid
        while result[node]['parent_id'] is not None:
            parent=result[node]['parent_id'];require(parent not in visited,'Cyclic parent-child spatial relationship detected')
            require(result[parent]['floor_id']==result[node]['floor_id'] and result[parent]['floor_id'] is not None,'Parent and child rooms must share a confirmed non-null floor_id')
            visited.add(parent);node=parent
    return result,None


def ancestor(a,b,metadata):
    node=metadata[b]['parent_id']
    while node is not None:
        if node==a:return True
        node=metadata[node]['parent_id']
    return False


def _intersection(a,b):
    return a.intersection(b)


def explicitly_unclassified(unit):
    return [str(name).strip().casefold() for name in unit.get('functions', [])] == ['unknown']


def check(units,coordinates,context=None,config=None):
    config=configuration(config,coordinates);tau=config['area_tolerance']
    ids=[u['id'] for u in units];require(len(set(ids))==len(ids),'Duplicate unit ID in spatial validity check')
    metadata,scope_error=scope_metadata(units,coordinates,context)
    rows={};polys={};pieces={uid:[] for uid in ids}
    for u in units:
        uid=u['id'];poly=geometry(u.get('geometry'),empty=True,allow_self_intersection=True)
        from .numerical_components import validate as validate_numerical,physical_geometry
        numerical=validate_numerical(u)
        if numerical:poly=physical_geometry(u)
        source_report=None
        if len(u.get('raw_geometry',[]))>1:
            from .source_integrity import inspect
            _,source_report=inspect(u['raw_geometry'],u.get('source_room_ids',[str(i) for i in range(len(u['raw_geometry']))]),coordinates,config)
        invalid=(source_report or {}).get('invalid_reason') or u.get('invalid_reason') or ('self_intersection' if not poly.is_valid else 'empty_generated_unit' if poly.is_empty else None)
        if not invalid and explicitly_unclassified(u):
            invalid='explicit_unclassified_generated_room'
        occupancy=None
        if invalid=='self_intersection':
            try:poly,occupancy=from_raw(u.get('raw_geometry') or [u.get('geometry')],u.get('fixed_obstacles',[]))
            except GEOSException as exc:
                require(False,f'Failed to construct occupancy evidence for room {uid}: {exc}',code='computation_failed')
        elif source_report and invalid in {'overlapping_composite_parts','empty_composite_parts'}:
            poly=geometry(source_report['occupancy_geometry'],empty=True)
            occupancy=dict(rule='union_of_original_valid_source_occupancy',geometry=source_report['occupancy_geometry'])
        polys[uid]=poly
        unknown=[]
        if scope_error:unknown.append(scope_error)
        elif metadata[uid]['floor_id'] is None:unknown.append('unknown_floor')
        # A fully submitted room whose area does not exceed the global floating-point tolerance is invalid rather than unknown.
        # Preserve its original area, identity, and denominator participation; its intersection with any other room cannot exceed the tolerance.
        if not invalid and poly.area<=tau:invalid='area_below_resolution'
        rows[uid]=dict(unit_id=uid,source_integrity=source_report,applicable=u.get('applicable',True),invalid_reason=invalid,
            area=None if invalid else poly.area,occupancy_area=poly.area,occupancy_evidence=occupancy,
            confirmed_pair_ids=[],unknown_pair_ids=[],uncertainties=unknown,
            conflicts=[],confirmed_union_overlap_area=0.,confirmed_union_overlap_fraction=None)
        if numerical:
            rows[uid]['numerical_component_interpretation']=dict(evidence_id=numerical['evidence_id'],
                ignored_source_component_indices=numerical['ignored_source_component_indices'],
                original_geometry_preserved=True,status=numerical['status'])
        if invalid=='self_intersection':
            from shapely.validation import explain_validity
            diagnostics=[explain_validity(geometry(raw,empty=True,allow_self_intersection=True))
                         for raw in (u.get('raw_geometry') or [u.get('geometry')])]
            if any(reason.startswith('Too few points in geometry component[') for reason in diagnostics):
                rows[uid]['generated_geometry_diagnostics']=dict(reasons=diagnostics,
                    defect='finite_degenerate_polygon_component',original_geometry_preserved=True,
                    interpretation='invalid_submitted_instance_not_missing_room_not_repaired')
    pairs=[]
    for a,b in combinations(sorted(ids),2):
        pair=dict(id='pair_'+digest([a,b])[:16],room_ids=[a,b],status=None,reason=None,intersection_area=None,intersection_geometry=None)
        ra,rb=rows[a],rows[b];pa,pb=polys[a],polys[b]
        if not ra['applicable'] or not rb['applicable']:
            pair.update(status='not_comparable',reason='predeclared_excluded_accessory')
        elif scope_error or metadata[a]['floor_id'] is None or metadata[b]['floor_id'] is None:
            pair.update(status='unknown',reason=scope_error or 'unknown_floor')
        elif metadata[a]['floor_id']!=metadata[b]['floor_id']:
            pair.update(status='not_comparable',reason='different_floors')
        elif ancestor(a,b,metadata) or ancestor(b,a,metadata):
            pair.update(status='not_comparable',reason='declared_parent_child')
        elif pa.is_empty or pb.is_empty:
            pair.update(status='no_conflict',reason='empty_occupancy',intersection_area=0.)
        elif min(pa.area,pb.area)<=tau:
            pair.update(status='no_conflict',reason='occupancy_area_upper_bound_within_tolerance',
                        intersection_area=None,intersection_area_upper_bound=min(pa.area,pb.area))
        else:
            try:
                inter=_intersection(pa,pb);area=inter.area
                require(math.isfinite(area),'Intersection area is not finite')
                pair['intersection_area']=area
                pair['occupancy_rule']=RULE if ra['occupancy_evidence'] or rb['occupancy_evidence'] else 'original_valid_geometry'
                pair['fraction_basis']='conflict_occupancy_area'
                pair['fraction_of_first']=area/pa.area;pair['fraction_of_second']=area/pb.area
                if area>tau:
                    relation='coincident' if pa.equals(pb) else 'containment' if pa.covers(pb) or pb.covers(pa) else 'partial_overlap'
                    pair.update(status='conflict',reason='inter_room_conflict',relation=relation,intersection_geometry=mapping(inter))
                    for uid,other,denom,other_area in [(a,b,pa.area,pb.area),(b,a,pb.area,pa.area)]:
                        rows[uid]['confirmed_pair_ids'].append(pair['id']);pieces[uid].append(inter)
                        rows[uid]['conflicts'].append(dict(pair_id=pair['id'],other_unit_id=other,intersection_area=area,
                            fraction_of_self=area/denom,fraction_of_other=area/other_area,relation=relation,
                            other_invalid_reason=rows[other]['invalid_reason'],fraction_basis='conflict_occupancy_area'))
                else:pair.update(status='no_conflict',reason='zero_or_numeric_area_noise')
            except GEOSException as exc:
                pair.update(status='unknown',reason='intersection_failed',error=str(exc))
        if pair['status']=='unknown':
            ra['unknown_pair_ids'].append(pair['id']);rb['unknown_pair_ids'].append(pair['id'])
        pairs.append(pair)
    for uid,row in rows.items():
        if pieces[uid]:
            try:
                area=unary_union(pieces[uid]).area;row['confirmed_union_overlap_area']=area
                row['confirmed_union_overlap_fraction']=min(1.,area/row['occupancy_area'])
            except GEOSException:
                row['uncertainties'].append('union_failed');row['confirmed_union_overlap_area']=None
        elif row['occupancy_area']>0:row['confirmed_union_overlap_fraction']=0.
        complete=not row['unknown_pair_ids'] and not row['uncertainties']
        row['check_complete']=complete;row['fraction_is_lower_bound']=not complete
        row['confirmed_union_overlap_fraction_is_available']=row['confirmed_union_overlap_fraction'] is not None
        row['status']='not_applicable' if not row['applicable'] else 'invalid' if row['invalid_reason'] else 'conflict' if row['confirmed_pair_ids'] else 'valid' if complete else 'unknown'
        row['reason_codes']=([row['invalid_reason']] if row['invalid_reason'] else [])+(['inter_room_conflict'] if row['confirmed_pair_ids'] else [])+row['uncertainties']
    report=dict(schema=VERSION,occupancy_rule=RULE,config=config,config_id=digest(config),coordinates=deepcopy(coordinates),
                spatial_context=deepcopy(context),units=rows,pairs=pairs)
    report['report_id']=digest(report)
    return report
