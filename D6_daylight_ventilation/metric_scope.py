"""Metric-scope exclusions for ordinary opaque internal doors and closed opaque entries; unresolved physical connectivity never implies zero ventilation."""
from copy import deepcopy
from shapely.geometry import LineString,shape,mapping
from shapely.ops import unary_union
from preprocessing.frozen import digest
from .apertures import dimensions

EPS=1e-7  # Shared aperture validation tolerance; never snaps or repairs geometry.


def unhosted_closed_entry_exclusion(source, context, config):
    """When an unhosted closed opaque entry cut lies wholly inside solid walls and is separated from all other openings, it does not affect O1/O2.

    Applies only to unhosted source entries and makes no passability claim. Every other
    opening must still have a complete cut and vertical span to certify absence of material conflict.
    """
    construction=config['construction'];ventilation=config['ventilation']
    if (source.get('kind')!='door' or source.get('role')!='entry'
        or source.get('glazed') is not False
        or source.get('source_glazed') is not None and source.get('source_glazed') is not False
        or source.get('room_ids')!=[]
        or context.get('geometry_completeness')!='complete'
        or context.get('semantics_complete') is not True
        or context.get('opening_resolution_status') not in {None,'complete'}
        or context.get('unresolved_opening_observations')
        or construction.get('door_glazing_policy')!='balcony_glass_other_opaque/1.0'
        or ventilation.get('entry_door')!='closed'
        or ventilation.get('method')!='opening_area_requirement_ratio'):
        return None
    data=source.get('aperture',{})
    if (data.get('schema')!='wall_aperture/1.0' or not data.get('basis')
        or data.get('faces')!=[] or data.get('verified_contacts') is not None
        or data.get('physical_faces') is not None or data.get('external_face') is not None):
        return None
    try:
        cut=shape(data['cut_geometry']);axis=LineString(source['segment'])
        wall=unary_union([shape(w['geometry']) for w in context.get('walls',[])])
        if (cut.geom_type!='Polygon' or cut.is_empty or not cut.is_valid or cut.area<=0
            or axis.is_empty or not axis.is_valid or axis.length<=0
            or not cut.covers(axis) or wall.is_empty or not wall.is_valid
            or not wall.covers(cut)):
            return None
        vertical=dimensions(source,construction)
        if vertical['opening_fraction']!=0:return None
        inventory=context.get('openings',[])
        if sum(o.get('id')==source['id'] for o in inventory)!=1:return None
        original=next(o for o in inventory if o.get('id')==source['id'])
        if any(original.get(k)!=source.get(k) for k in ['kind','role','room_ids','segment','aperture']):return None
        # Use the full source cut for conservative conflict checking, not just verified sub-contacts or allocated resources.
        separated=[]
        for other in inventory:
            if other['id']==source['id']:continue
            other_cut=shape(other['aperture']['cut_geometry'])
            if (other_cut.geom_type!='Polygon' or other_cut.is_empty
                or not other_cut.is_valid or other_cut.area<=0):return None
            other_vertical=dimensions(other,construction)
            vertical_gap=max(vertical['sill_m'],other_vertical['sill_m'])-min(vertical['head_m'],other_vertical['head_m'])
            planar_gap=cut.distance(other_cut)
            # Touching or near-precision contact is not certified separate; distinct elevations with clear separation remain independent.
            if planar_gap<=EPS and vertical_gap<=EPS:return None
            separated.append(dict(id=other['id'],source_aperture_sha256=digest(other['aperture']),
                planar_separation_m=planar_gap,vertical_separation_m=vertical_gap))
    except (KeyError,TypeError,ValueError):
        return None
    proof=dict(schema='d6_closed_entry_metric_scope/1.0',
        status='physical_host_unresolved_but_O1_O2_independent',source_opening_id=source['id'],
        original_geometry_preserved=True,source_aperture_sha256=digest(data),
        source_wall_sha256=digest(context['walls']),source_opening_inventory_sha256=digest(inventory),
        geometry_completeness='complete',cut_fully_covered_by_actual_wall=True,
        other_opening_separations=separated,vertical_reference=vertical,
        O1=dict(basis='closed_opaque_surface_uses_same_frozen_reference_as_wall',
            wall_reflectance=construction['wall_reflectance'],cut_wall=False),
        O2=dict(basis='frozen_entry_door_closed',adds_resource=False),
        physical_air_or_light_transmission='host_and_aperture_connectivity_not_inferred',
        navigation='no_D5_passability_or_failure_claim')
    proof['evidence_id']=digest(proof)
    return proof


def opaque_internal_door_exclusion(source, units, zones, context, enclosure, config):
    """Certify only that O1/O2 are independent of this unresolved internal door, without asserting passability, airflow, or opening area."""
    if (source.get('kind')!='door' or source.get('role')!='interior'
        or source.get('glazed') is not False or source.get('source_glazed') is True
        or context.get('geometry_completeness')!='complete'
        or context.get('semantics_complete') is not True
        or context.get('boundary_mode')!='independent_exposed_unit'
        or context.get('open_courtyards') or context.get('boundary_overrides')
        or config['construction']['door_glazing_policy']!='balcony_glass_other_opaque/1.0'
        or config['ventilation']['method']!='opening_area_requirement_ratio'):
        return None
    data=source.get('aperture',{})
    if (data.get('schema')!='wall_aperture/1.0' or not data.get('basis')
        or data.get('faces')!=[] or data.get('physical_faces') is not None
        or data.get('verified_contacts') is not None or data.get('external_face') is not None):return None
    declared=source.get('room_ids',[])
    if len(declared)!=2 or len(set(declared))!=2:return None
    by={u['id']:u for u in units}
    if any(uid not in by or by[uid]['status']!='valid' or 'Balcony' in by[uid]['functions'] for uid in declared):return None
    # Unknown or non-empty invalid rooms could still provide real contacts; never omit them to claim only two hosts exist.
    if any(u['status']!='valid' and u.get('geometry') for u in units):return None
    try:
        cut=shape(data['cut_geometry']);axis=LineString(source['segment'])
        if cut.geom_type!='Polygon' or not cut.is_valid or cut.area<=0 or not cut.buffer(EPS).covers(axis):return None
        wall=unary_union([shape(w['geometry']) for w in context.get('walls',[])])
        if wall.is_empty or not wall.is_valid or cut.difference(wall).area>EPS:return None
        if enclosure.is_empty or not enclosure.contains(cut.buffer(EPS)):return None
        contacts={}
        for u in units:
            if not u.get('geometry'):continue
            room=shape(u.get('physical_geometry',u['geometry']))
            if not room.is_valid or cut.intersection(room).area>EPS:return None
            actual=cut.boundary.intersection(room.boundary)
            # Require exact geometric boundary intersection; near-misses without actual contact do not qualify.
            if actual.length>EPS:contacts[u['id']]=actual
        if set(contacts)!=set(declared):return None
        zone_hosts={}
        for uid,contact in contacts.items():
            matches=[z['id'] for z in zones if z['unit_id']==uid and contact.difference(shape(z['geometry']).boundary.buffer(EPS)).length<EPS]
            if len(matches)!=1:return None
            zone_hosts[uid]=matches[0]
    except (KeyError,TypeError,ValueError):return None
    proof=dict(schema='d6_internal_door_metric_scope/1.0',
        status='physical_connectivity_unresolved_but_O1_O2_independent',
        source_opening_id=source['id'],source_aperture_sha256=digest(data),
        original_geometry_preserved=True,geometry_completeness='complete',
        actual_contact_faces=[dict(room_id=uid,geometry=mapping(contacts[uid]),length_m=contacts[uid].length) for uid in sorted(contacts)],
        actual_zone_hosts=zone_hosts,source_room_ids=deepcopy(declared),
        outside_clearance_m=cut.distance(enclosure.boundary),
        O1=dict(basis='ordinary_opaque_closed_surface_uses_same_reference_as_wall',wall_reflectance=config['construction']['wall_reflectance'],cut_wall=False),
        O2=dict(basis='existing_opening_area_metric_only_uses_exterior_or_balcony_resources',adds_resource=False),
        physical_air_or_light_transmission='not_inferred_zero_or_positive',
        navigation='no_D5_passability_claim',
        connection_diagnostics='retain_unknown_internal_connection')
    proof['evidence_id']=digest(proof)
    return proof
