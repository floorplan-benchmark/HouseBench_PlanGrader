"""Shared coordinate contract and fixed occupancy interpretation; self-intersecting predictions can be scored for similarity while GT must remain valid, without rewriting original geometries."""
from copy import deepcopy
from itertools import combinations
from preprocessing.geometry_rules import geometry,require,finite,validate_bounds,adjacent,GEOMETRY_VERSION
from preprocessing.frozen import digest
from preprocessing.occupancy import from_raw
from preprocessing.wall_interfaces import resolve_wall_interfaces

REFERENCE_ENVELOPE_AREA_EPS_M2=1e-10
REFERENCE_ENVELOPE_DISTANCE_EPS_M=1e-8


def reference_envelope_validation(units,envelope):
    """Allow only a tiny numerical tolerance for the coverage predicate; never clip or buffer any scored geometry."""
    rows=[]
    for uid,room in units.items():
        polygon=room['shape'];exact=envelope.covers(polygon)
        outside_area=0. if exact else polygon.difference(envelope).area
        numerical_only=(not exact and outside_area<=REFERENCE_ENVELOPE_AREA_EPS_M2
                        and envelope.buffer(REFERENCE_ENVELOPE_DISTANCE_EPS_M).covers(polygon))
        require(exact or numerical_only,'GT net room extends outside the registered unified envelope: '+uid,code='invalid_reference')
        rows.append(dict(room_id=uid,exactly_covered=bool(exact),outside_area_m2=float(outside_area),
                         accepted_numerical_boundary=bool(numerical_only)))
    return dict(policy='reference_envelope_boolean_numerical_tolerance/1.0',
        area_tolerance_m2=REFERENCE_ENVELOPE_AREA_EPS_M2,distance_tolerance_m=REFERENCE_ENVELOPE_DISTANCE_EPS_M,
        basis='floating_point_boolean_predicate_stability_not_geometric_repair_or_allowed_design_error',
        geometry_modified=False,buffer_used_for_validation_only=True,rooms=rows)


def layout(data,profile,*,reference=False):
    role='reference' if reference else 'generated'
    require(isinstance(data,dict) and data.get('schema')=='similarity_layout/1.0',role+' requires schema similarity_layout/1.0')
    require(isinstance(data.get('case_id'),str) and data['case_id'],'Missing case_id')
    coordinates=data.get('coordinates',{})
    require(isinstance(coordinates,dict),'coordinates must be a JSON object')
    require(coordinates.get('unit')=='m' and coordinates.get('x')=='right' and coordinates.get('y')=='down'
            and coordinates.get('frame_id'),'GT comparison requires an explicit metric coordinate frame (unit=m, x=right, y=down, non-empty frame_id)')
    require(isinstance(data.get('rooms'),list),'rooms must be an explicit list (use [] for an empty result)')
    units={};empty=[];interpretations=[]
    for r in data['rooms']:
        require(isinstance(r,dict) and isinstance(r.get('id'),str) and r['id'] and r['id'] not in units,'Invalid or duplicate room id')
        require(r.get('type') in profile['palette'],'Room type is not normalized to the frozen common semantic vocabulary: '+str(r.get('type')))
        require('geometry' in r,'Missing geometry field cannot be treated as an ungenerated room')
        raw=geometry(r['geometry'],empty=True,allow_self_intersection=True)
        p=raw;interpretation=None
        if not raw.is_valid:
            require(not reference,f'GT room {r["id"]} is self-intersecting; fix the reference data first',code='invalid_reference')
            require(profile['self_intersection_policy']=='fixed_even_odd_occupancy','Legacy strict protocol does not interpret self-intersecting generated rooms',code='scoring_precondition_failed')
            p,evidence=from_raw([r['geometry']])
            interpretation=dict(evidence,unit_id=r['id'],purpose='D1_similarity_occupancy_interpretation',
                original_geometry_valid=False,original_geometry_preserved=True,
                empty_after_fill=p.is_empty,quality_validity_restored=False,
                boundary_for_rendering='original_submitted_rings')
            interpretations.append(interpretation)
        units[r['id']]=dict(row=deepcopy(r),shape=p,raw_shape=raw,interpretation=interpretation)
        if p.is_empty:empty.append(r['id'])
    require(not reference or units and not empty,'GT layout is empty or contains an empty reference room instance',code='invalid_reference')
    overlap=[]
    for (a,pa),(b,pb) in combinations(units.items(),2):
        area=pa['shape'].intersection(pb['shape']).area
        if area>profile['overlap_area_tolerance']:overlap.append(dict(room_ids=[a,b],area=area))
    require(not reference or not overlap,'GT contains substantial room overlaps; fix the reference data first',code='invalid_reference')
    return dict(source=data,units=units,empty_ids=empty,overlaps=overlap,interpretations=interpretations)


def reference(data,p):
    require(isinstance(data,dict) and data.get('schema')=='gt_reference/1.0','Reference object requires schema gt_reference/1.0')
    require(isinstance(data.get('reference_id'),str) and data['reference_id'] and isinstance(data.get('source_provenance'),dict)
            and data['source_provenance'],'GT reference must provide a non-empty reference_id and source_provenance')
    require(data.get('reference_sha256')==digest({k:v for k,v in data.items() if k!='reference_sha256'}),'GT reference_sha256 digest mismatch')
    result=layout(data['layout'],p,reference=True)
    declared=data['layout'].get('envelope')
    if declared is not None:
        require(isinstance(declared,dict) and declared.get('basis') and declared.get('source'),'GT envelope must specify a non-empty basis and source',code='invalid_reference')
        envelope=geometry(declared.get('geometry'))
        result['envelope_validation']=reference_envelope_validation(result['units'],envelope)
    require(isinstance(data.get('canvas'),dict),'GT canvas must be a JSON object')
    bounds=data['canvas'].get('bounds')
    require(isinstance(bounds,list) and len(bounds)==4 and all(finite(x) for x in bounds)
            and bounds[2]>bounds[0] and bounds[3]>bounds[1] and data['canvas'].get('basis'),'Missing or invalid fixed canvas bounds or basis')
    require(finite(bounds[2]-bounds[0]) and finite(bounds[3]-bounds[1]),'Fixed canvas span overflow',code='invalid_reference')
    return result


def adjacency_data(checked):
    """Validate per-layout wall and boundary evidence for graph construction and evaluation representation; never reads the opposite side."""
    data=checked['source'];rows=checked['units'];active={k:v for k,v in rows.items() if not v['shape'].is_empty}
    ctx=data.get('adjacency_context',{})
    require(isinstance(ctx,dict) and ctx.get('bounds_mode') in {'room_geometry','provided'} and ctx.get('walls_status') in {'none','provided'},'Both layouts must specify a valid adjacency_context (bounds_mode and walls_status)')
    walls=data.get('walls',[])
    require(isinstance(walls,list) and (ctx['walls_status']!='none' or not walls),'Inconsistent walls declaration')
    require(ctx['walls_status']!='provided' or 'walls' in data,'walls_status is provided but walls data is missing')
    for w in walls:
        require(isinstance(w,dict),'Each wall entry must be a JSON object')
        ids=w.get('room_ids')
        require(isinstance(ids,list) and len(ids)==2 and all(isinstance(i,str) for i in ids)
                and len(set(ids))==2 and set(ids)<=set(rows),'Invalid wall room_ids reference')
        require(finite(w.get('thickness',0)) and w.get('thickness',0)>=0,'Invalid wall thickness')
        geometry(dict(type='LineString',coordinates=[w['start'],w['end']]),'line')
    bounds={}
    for uid,r in active.items():
        b=geometry(r['row'].get('bounds_geometry')) if ctx['bounds_mode']=='provided' else r['shape']
        if ctx['bounds_mode']=='provided':validate_bounds(r['shape'],b,[w for w in walls if uid in w['room_ids']])
        bounds[uid]=b
    return active,walls,bounds


def graph(checked,p):
    active,walls,bounds=adjacency_data(checked)
    cfg=p['evaluation_representation']
    walls,audit=resolve_wall_interfaces({uid:r['raw_shape'] for uid,r in checked['units'].items()},
        checked['source'].get('wall_source_segments',walls),
        evidence_tolerance_m=cfg['wall_evidence_tolerance_m'],max_gap_m=cfg['max_supported_wall_gap_m'])
    edges=[]
    for a,b in combinations(sorted(active),2):
        if adjacent(active[a]['shape'],active[b]['shape'],bounds[a],bounds[b],
                    [w for w in walls if set(w['room_ids'])=={a,b}],bounds_validated=True,
                    other_rooms=[r['shape'] for i,r in active.items() if i not in {a,b}],
                    overlap_area_tolerance=p['overlap_area_tolerance']):edges.append([a,b])
    return dict(nodes=[dict(id=k,type=r['row']['type']) for k,r in sorted(active.items())],edges=edges,
                basis=GEOMETRY_VERSION,wall_association=audit,excluded_empty_ids=checked['empty_ids'],
                occupancy_interpreted_ids=[r['unit_id'] for r in checked.get('interpretations',[])],
                node_policy='one_original_instance_per_nonempty_occupancy_not_one_face')
