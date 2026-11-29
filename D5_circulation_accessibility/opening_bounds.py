"""Upper bounds on passage capacity for known source cuts; certifies non-passability only, without claiming air or light blockage."""
import math
from shapely.geometry import LineString,shape,mapping,box
from shapely.ops import unary_union
from preprocessing.frozen import digest


def cannot_admit_agent(opening, context, rooms, walls, radius, tolerance, quad_segs):
    if (context.get('geometry_completeness')!='complete'
        or context.get('opening_resolution_status')=='partial'
        or context.get('unresolved_opening_observations')
        or context.get('obstacles_status') not in {'none','provided'}
        or context.get('separator_mode') not in {'room_boundaries','provided'}
        or opening.get('kind') not in {'door','open_passage'}
        or opening.get('role')!='interior' or walls.is_empty or not walls.is_valid):return None
    blocked=blocked_room_contact(opening,context,rooms,walls,radius,tolerance,quad_segs)
    if blocked is not None:return blocked
    data=opening.get('aperture') or {}
    if (data.get('schema')!='wall_aperture/1.0' or not data.get('basis')
        or data.get('faces')!=[] or data.get('physical_faces') is not None
        or data.get('verified_contacts') is not None or data.get('external_face') is not None):return None
    hosts=opening.get('room_ids',[])
    if len(hosts)!=2 or len(set(hosts))!=2 or not set(hosts)<=set(rooms):return None
    cut=shape(data['cut_geometry']);axis=LineString(opening['segment'])
    if (cut.geom_type!='Polygon' or not cut.is_valid or cut.area<=0
        or not cut.buffer(tolerance).covers(axis)
        or cut.difference(walls).area>tolerance*tolerance):return None
    contacts={}
    for uid,room in rooms.items():
        if not room.is_valid or cut.intersection(room).area>tolerance*tolerance:return None
        actual=cut.boundary.intersection(room.boundary)
        if actual.length>tolerance:contacts[uid]=actual
    if set(contacts)!=set(hosts):return None
    # Include all potentially passable source cuts in the optimistic free domain so adjacent, overlapping, or unresolved doors are never omitted.
    candidates=[]
    for source in context['openings']:
        if source.get('kind')=='window':continue  # Windows are excluded as floor passages in D5.
        if source.get('kind') not in {'door','open_passage'}:return None
        aperture=source.get('aperture') or {}
        if aperture.get('schema')!='wall_aperture/1.0' or not aperture.get('cut_geometry'):return None
        potential=shape(aperture['cut_geometry'])
        if potential.geom_type!='Polygon' or not potential.is_valid or potential.is_empty:return None
        candidates.append((source,potential))
    if len({s['id'] for s,_ in candidates})!=len(candidates):return None
    if not any(s['id']==opening['id'] and g.equals(cut) for s,g in candidates):return None
    component_ids={opening['id']};component=cut
    while True:
        nearby=[(s,g) for s,g in candidates if s['id'] not in component_ids and g.distance(component)<=tolerance]
        if not nearby:break
        component_ids.update(s['id'] for s,_ in nearby);component=unary_union([component,*[g for _,g in nearby]])
    members=[(s,g) for s,g in candidates if s['id'] in component_ids]
    if any(s.get('role')!='interior' for s,_ in members):return None
    coverage=unary_union([walls,*rooms.values()])
    if not coverage.contains(component.buffer(tolerance)):return None
    x0,y0,x1,y1=component.bounds
    diameter_bound=math.hypot(x1-x0,y1-y0)+2*tolerance
    # This branch applies only when the entire connected cut component is strictly smaller than the agent diameter.
    if diameter_bound>=2*(radius-tolerance):return None
    all_cuts=unary_union([g for _,g in candidates])
    # Ignoring fixed obstacles and functional separators while opening all source cuts can only enlarge free space, never cause false failures.
    upper_floor=unary_union([*rooms.values(),all_cuts]).buffer(tolerance,join_style=2)
    optimistic_radius=radius-tolerance
    forbidden=upper_floor.boundary.buffer(optimistic_radius,quad_segs=quad_segs)
    possible_centers=upper_floor.difference(forbidden)
    if not possible_centers.intersection(component.buffer(tolerance)).is_empty:return None
    proof=dict(schema='d5_cut_union_capacity_bound/1.0',status='known_no_agent_crossing',
        opening_id=opening['id'],agent_radius_m=radius,agent_diameter_m=2*radius,
        connected_cut_ids=sorted(component_ids),connected_cut_geometry=mapping(component),
        connected_cut_diameter_upper_bound_m=diameter_bound,
        entire_component_inside_known_generated_coverage=True,
        all_possible_cut_sha256={s['id']:digest(s['aperture']['cut_geometry']) for s,_ in candidates},
        actual_contact_faces=[dict(room_id=uid,geometry=mapping(g),length_m=g.length) for uid,g in sorted(contacts.items())],
        optimistic_floor_geometry=mapping(upper_floor),optimistic_center_domain_geometry=mapping(possible_centers),
        optimistic_radius_m=optimistic_radius,geometry_tolerance_m=tolerance,
        buffer_quad_segs=quad_segs,component_contains_possible_agent_center=False,
        source_geometry_preserved=True,physical_air_or_light_connectivity='unknown_not_declared_zero',
        original_cut_retained_for_swept_disk_clearance=True,
        interpretation='no_agent_center_can_use_this_entire_cut_component_even_when_all_other_source_cuts_and_room_interfaces_are_optimistically_open')
    proof['evidence_id']=digest(proof)
    return proof


def complete_entry_union_bound(context, rooms, walls, entry_room_ids, radius, tolerance, quad_segs):
    """Certify that the entry cannot admit the configured disk when even the optimistic domain is disconnected from the exterior.

    All non-wall space is opened, including unassigned voids, with fixed obstacles and
    functional separators ignored. This domain is strictly an upper bound for certifying
    failure and is never used to construct passing routes.
    """
    from preprocessing.aperture_interfaces import unusable_opening_evidence
    if (context.get('geometry_completeness')!='complete'
        or context.get('opening_resolution_status','complete')!='complete'
        or context.get('unresolved_opening_observations')
        or not entry_room_ids or not set(entry_room_ids)<=set(rooms)
        or walls.is_empty or not walls.is_valid
        or walls.geom_type not in {'Polygon','MultiPolygon'}
        or any(not g.is_valid or g.geom_type not in {'Polygon','MultiPolygon'} for g in rooms.values())):
        return None
    if not (math.isfinite(radius) and math.isfinite(tolerance) and 0<tolerance<radius/4
            and isinstance(quad_segs,int) and quad_segs>=8):
        return None
    cuts=[];cut_hashes={};ignored={}
    for opening in context.get('openings',[]):
        if opening.get('kind')=='window':
            continue  # Fixed D5 definition: windows are not floor-level passages.
        if opening.get('kind') not in {'door','open_passage'}:
            return None
        oid=opening.get('id')
        if not isinstance(oid,str) or not oid or oid in cut_hashes or oid in ignored:
            return None
        unusable=unusable_opening_evidence(opening,geometry_completeness='complete')
        if unusable is not None:
            ignored[oid]=digest(unusable)
            continue
        aperture=opening.get('aperture') or {}
        raw=aperture.get('cut_geometry')
        if aperture.get('schema')!='wall_aperture/1.0' or raw is None:
            return None
        cut=shape(raw)
        if cut.is_empty or not cut.is_valid or cut.geom_type not in {'Polygon','MultiPolygon'}:
            return None
        cuts.append(cut);cut_hashes[oid]=digest(raw)
    selected=(context.get('entry') or {}).get('opening_id')
    if selected not in cut_hashes:
        return None
    occupied=unary_union([walls,*rooms.values()])
    target=unary_union([rooms[uid] for uid in entry_room_ids])
    if occupied.is_empty or not occupied.is_valid or target.is_empty:
        return None
    bounds=unary_union([occupied,*cuts]).bounds
    if not all(math.isfinite(x) for x in bounds) or 32*max(math.ulp(max(1.,abs(x))) for x in bounds)>tolerance:
        return None  # Do not treat an empty boolean result as a disconnection proof when coordinate precision is insufficient.
    # Pad the exterior by four radii; all unoccupied space (including enclosed voids/holes) is treated
    # as optimistic exterior start space, strictly more permissive than true exterior, so it only certifies failure.
    pad=4*radius+8*tolerance
    x0,y0,x1,y1=bounds;world=box(x0-pad,y0-pad,x1+pad,y1+pad)
    all_cuts=unary_union(cuts)
    upper_floor=world.difference(walls.difference(all_cuts)).buffer(tolerance,join_style=2)
    if not upper_floor.is_valid:
        return None
    # Positive buffer arcs form an inscribed polygon and radius is reduced by tolerance, so the forbidden region only shrinks.
    possible=upper_floor.difference(upper_floor.boundary.buffer(radius-tolerance,quad_segs=quad_segs))
    # Relax only the derived center domain to enclose critical contact and boolean roundoff without altering source rooms or cuts.
    possible=possible.buffer(tolerance,join_style=2)
    outside=world.difference(occupied.buffer(tolerance,join_style=2))
    if not possible.is_valid or outside.is_empty:
        return None
    def parts(g):
        if g.is_empty:return []
        if g.geom_type=='Polygon':return [g]
        return [p for child in getattr(g,'geoms',[]) for p in parts(child)]
    components=parts(possible)
    outside_indices=[];target_indices=[]
    for index,component in enumerate(components):
        external=component.intersects(outside)
        interior=component.intersects(target)
        if external:outside_indices.append(index)
        if interior:target_indices.append(index)
        if external and interior:
            return None  # An optimistic connection only prevents proving failure; it never proves real passage.
    proof=dict(schema='d5_complete_entry_cut_union_bound/1.0',status='known_no_external_agent_access',
        opening_id=selected,entry_host_unit_ids=sorted(entry_room_ids),agent_radius_m=radius,
        geometry_tolerance_m=tolerance,buffer_quad_segs=quad_segs,world_padding_m=pad,
        source_wall_geometry_sha256=digest(mapping(walls)),
        source_room_geometry_sha256={uid:digest(mapping(g)) for uid,g in sorted(rooms.items())},
        all_passage_cut_sha256=cut_hashes,ignored_confirmed_unusable_opening_evidence_sha256=ignored,
        unknown_opening_observations_present=False,opening_inventory_declared_complete=True,
        all_unassigned_voids_treated_as_possible_exterior=True,
        fixed_obstacles_and_functional_separators_ignored=True,
        optimistic_radius_m=radius-tolerance,derived_center_relaxation_m=tolerance,
        optimistic_floor_geometry=mapping(upper_floor),optimistic_center_domain_geometry=mapping(possible),
        optimistic_exterior_start_geometry=mapping(outside),center_component_count=len(components),
        exterior_component_indices=outside_indices,entry_host_component_indices=target_indices,
        exterior_to_entry_host_component_exists=False,source_geometry_preserved=True,
        positive_passage_not_inferred=True,
        interpretation='no_external_to_entry_host_path_even_after_all_known_cuts_are_open_and_all_nonwall_space_is_free')
    proof['evidence_id']=digest(proof)
    return proof


def blocked_room_contact(opening, context, rooms, walls, radius, tolerance, quad_segs):
    """Prove a disk cannot enter either declared host, even with every known cut fully open."""
    if (context.get('geometry_completeness') != 'complete' or context.get('opening_resolution_status') == 'partial'
            or context.get('unresolved_opening_observations') or opening.get('connectivity_status') != 'unverified_other_side'
            or opening.get('role') != 'interior' or opening.get('kind') != 'door'):
        return None
    hosts = opening.get('room_ids', [])
    aperture = opening.get('aperture') or {}
    if (len(set(hosts)) != 2 or not set(hosts) <= rooms.keys() or aperture.get('verified_contacts')
            or aperture.get('faces') or aperture.get('physical_faces') or not aperture.get('cut_geometry')):
        return None
    cuts = []
    for candidate in context.get('openings', []):
        if candidate.get('kind') == 'window':
            continue
        data = candidate.get('aperture') or {}
        if candidate.get('kind') not in {'door', 'open_passage'} or not data.get('cut_geometry'):
            return None
        g = shape(data['cut_geometry'])
        if g.is_empty or not g.is_valid or g.geom_type != 'Polygon':
            return None
        cuts.append(g)
    cut = shape(aperture['cut_geometry'])
    if not walls.is_valid or walls.is_empty or not walls.buffer(tolerance).covers(cut):
        return None
    # Include connected cuts, so a neighbouring real doorway cannot be lost from the upper bound.
    component = cut
    while True:
        extended = unary_union([component, *[g for g in cuts if g.distance(component) <= tolerance]])
        if extended.equals(component):
            break
        component = extended
    remaining = walls.difference(unary_union(cuts))
    # Erode obstacles before buffering with an inscribed disk. Exterior, rooms, omitted obstacles
    # and all other space are available in this optimistic center domain.
    forbidden = remaining.buffer(-tolerance).buffer(radius-tolerance, quad_segs=quad_segs)
    probe = component.buffer(tolerance)
    faces = {uid: rooms[uid].boundary.intersection(probe) for uid in hosts}
    if any(face.is_empty or face.length <= tolerance for face in faces.values()):
        return None
    blocked = [uid for uid, face in faces.items() if forbidden.contains(face)]
    if not blocked:
        return None
    return dict(schema='d5_impossible_host_contact/1.0',status='known_no_agent_crossing',
                opening_id=opening['id'], blocked_host_ids=blocked, agent_radius_m=radius,
                actual_contact_faces={uid:mapping(face) for uid,face in faces.items()},
                all_submitted_passage_cuts_open=True, other_obstacles_ignored=True,
                original_cut_retained_for_swept_disk_clearance=True, geometry_tolerance_m=tolerance,
                source_geometry_preserved=True, physical_air_or_light_connectivity='not_assessed')
