"""Actual opening and continuous interior connectivity evidence; no sampling, scoring, or human clear-width checks."""
from copy import deepcopy
from itertools import combinations
import shapely
from shapely.geometry import shape,LineString,Point,mapping,GeometryCollection
from shapely.ops import unary_union,polygonize
from .geometry_rules import require,geometry
from .aperture_interfaces import validate_aperture,unusable_opening_evidence,unconnected_drawn_door,offset_drawn_contacts
from .aperture_eligibility import select as eligible_aperture
from .numerical_components import physical_geometry
from .occupancy import from_raw
from . import unit_lineage
from .frozen import digest

VERSION='actual_opening_topology/1.2'
GRID=1e-8
CONTACT=1e-7


def polygons(g):
    if g.is_empty:return []
    if g.geom_type=='Polygon':return [g]
    return [p for c in getattr(g,'geoms',[]) for p in polygons(c)]


def lines(g):
    if g.is_empty:return []
    if g.geom_type in {'LineString','LinearRing'}:return [LineString(g)]
    return [p for c in getattr(g,'geoms',[]) for p in lines(c)]


def build(packet):
    """Supports both finite-thickness wall apertures and zero-thickness wall lines; returns all connected components and remaining barrier lines."""
    ctx=unit_lineage.circulation_context(packet['visual_context'],unit_lineage.build(packet['units']))
    states=packet['spatial_validity']['units']
    require(ctx.get('boundary_information')=='complete' and ctx.get('boundary_basis'),'Complete boundary_information and boundary_basis are required',code='scoring_precondition_failed')
    rooms={u['id']:physical_geometry(u) for u in packet['units'] if states[u['id']]['status']=='valid' and u.get('applicable')}
    require(rooms,'No valid applicable rooms available',code='scoring_precondition_failed')
    walls=unary_union([geometry(w['geometry']) for w in ctx.get('walls',[])])
    partition_model=ctx.get('partition_wall_model')=='room_boundaries_with_apertures/1.0'
    barriers=unary_union([p.boundary for p in rooms.values()]+[geometry(w['geometry'],'line') for w in ctx.get('separators',[])]) if partition_model else unary_union([geometry(w['geometry'],'line') for w in ctx.get('separators',[])])
    entry=ctx.get('entry',{})
    if not partition_model and not entry and ctx.get('entry_point'):
        entry=dict(status='provided',point=ctx['entry_point'],basis='explicit_free_domain_entry_point')
    require(entry.get('status') in {'provided','missing'},'Entry status must be explicitly provided or missing',code='scoring_precondition_failed')
    cuts=[];passages=[];entries=[];accepted=[];rejected=[];contacts=[];host_selections={}
    for original in ctx.get('openings',[]):
        o=dict(original,id=original.get('id') or 'geometry_'+digest(original)[:16])
        if o.get('kind') not in {'door','open_passage'}:continue
        failure=unusable_opening_evidence(o,geometry_completeness=ctx.get('geometry_completeness'))
        if failure is None:failure=unconnected_drawn_door(o,rooms,ctx.get('geometry_completeness'))
        if failure is not None:rejected.append(failure);continue
        failed_ids={uid for uid,state in states.items() if state['status'] in {'invalid','conflict'}}
        selected,host_selection=eligible_aperture(o,failed_ids)
        if host_selection:host_selections[o['id']]=host_selection
        if selected is None:
            rejected.append(dict(opening_id=o['id'],reason='confirmed_failed_host_components',evidence=host_selection));continue
        o=selected
        is_external=o.get('role')=='entry' or o['id']==entry.get('opening_id')
        # Additional exterior doors remain real openings, but only the designated main entry serves as the connectivity root.
        selected=entry.get('opening_id')
        is_entry=entry.get('status')=='provided' and (
            o['id']==selected if selected else o.get('role')=='entry' and not entry.get('point'))
        if o.get('aperture'):
            declared=set(o.get('room_ids',[]))
            if not declared<=set(rooms):
                rejected.append(dict(opening_id=o['id'],reason='invalid_or_conflicting_host'));continue
            require(o.get('width_status')=='known','Opening width_status must be known',code='scoring_precondition_failed')
            observed=offset_drawn_contacts(o,rooms,walls) if ctx.get('geometry_completeness')=='complete' else None
            if observed is not None:
                passages.append(observed['cut']);cuts.append(observed['cut'])
                contacts.append(observed['record']);accepted.append(o['id']);continue
            portal=validate_aperture(o,rooms,walls)
            for c in portal['components']:
                passages.append(c['cut']);cuts.append(c['cut'])
                contacts.append(dict(opening_id=o['id'],component_id=c['id'],width_m=c['clear_width_m'],source_room_ids=[f['room_id'] for f in c['faces']]))
                if is_entry:entries.append(c['cut'])
            accepted.append(o['id'])
        elif not partition_model and o.get('cut_geometry'):
            cut=geometry(o['cut_geometry']);host=next((w for w in ctx.get('walls',[]) if w.get('id')==o.get('wall_id')),None)
            require(host is not None and cut.intersection(geometry(host['geometry'])).area>0,'Aperture cut_geometry does not intersect the referenced solid wall',code='scoring_precondition_failed')
            ids=o.get('room_ids',[])
            require(len(ids)==2 and len(set(ids))==2 and set(ids)<=set(rooms),'Aperture cut_geometry must reference two distinct valid rooms',code='scoring_precondition_failed')
            require(all(cut.buffer(CONTACT).intersects(rooms[r]) for r in ids),'Aperture cut_geometry does not contact both host rooms',code='scoring_precondition_failed')
            passages.append(cut);cuts.append(cut);accepted.append(o['id'])
        else:
            require(o.get('segment') and o.get('width_status')=='known','Opening segment and known width_status are required',code='scoring_precondition_failed')
            line=LineString(o['segment'])
            require(abs(line.length-o.get('effective_width',0))<=1e-6,'Opening effective_width does not match segment length',code='scoring_precondition_failed')
            hosts=[rid for rid,p in rooms.items() if line.difference(p.boundary.buffer(CONTACT)).length<CONTACT]
            if line.length<=0 or not (len(hosts)==1 if is_external else len(hosts)>=2):
                rejected.append(dict(opening_id=o['id'],reason='not_on_valid_continuous_interface'));continue
            cuts.append(line);accepted.append(o['id'])
            if is_entry:entries.append(line)
    invalid=[]
    for u in packet['units']:
        if states[u['id']]['status'] in {'invalid','conflict'} and states[u['id']].get('occupancy_area'):
            p,_=from_raw(u['raw_geometry']);invalid.append(p)
    obstacles=unary_union([geometry(w['geometry']) for w in ctx.get('fixed_obstacles',[])]+invalid)
    remaining_wall=walls.difference(unary_union(passages))
    original_floor=(unary_union([*rooms.values(),*passages]) if partition_model else geometry(ctx.get('floor_domain'))).difference(unary_union([remaining_wall,obstacles]))
    original_floor=unary_union(polygons(original_floor))
    require(not original_floor.is_empty and original_floor.is_valid,'Actual free floor domain is empty or invalid',code='scoring_precondition_failed')
    floor=shapely.set_precision(original_floor,GRID)
    barriers=shapely.set_precision(barriers.difference(unary_union(cuts).buffer(CONTACT)).intersection(floor),GRID)
    # Partition only along existing linework; intersect to retain the source free domain without buffering or filling holes.
    cells=[]
    linework=unary_union([floor.boundary,barriers])
    for p in polygonize(linework):
        if floor.covers(p.representative_point()):cells.extend(polygons(p.intersection(floor)))
    covered=unary_union(cells)
    area_residue=covered.symmetric_difference(floor).area
    require(area_residue<=1e-10 and covered.buffer(GRID).covers(floor) and floor.buffer(GRID).covers(covered),
            'Continuous free-domain partitioning produced an unexplained area discrepancy',code='evaluation_error')
    # polygonize isolates regions enclosed by barrier lines; only positive-length unblocked shared edges connect adjacent cells.
    edges=[];adj=[set() for _ in cells]
    for i,j in combinations(range(len(cells)),2):
        shared=cells[i].boundary.intersection(cells[j].boundary)
        clear=shared.difference(barriers)
        if clear.length>CONTACT:
            adj[i].add(j);adj[j].add(i);edges.append([i,j])
    groups=[];remaining=set(range(len(cells)))
    while remaining:
        stack=[min(remaining)];seen=set()
        while stack:
            k=stack.pop()
            if k in seen:continue
            seen.add(k);stack.extend(adj[k]-seen)
        remaining-=seen;groups.append(sorted(seen))
    components=[unary_union([cells[i] for i in group]) for group in groups]
    roots=[]
    for i,c in enumerate(components):
        if any((g.geom_type=='LineString' and c.boundary.intersection(g.buffer(CONTACT)).length>10*CONTACT)
               or (g.geom_type!='LineString' and c.intersection(g).area>1e-10) for g in entries):roots.append(i)
    if not partition_model and entry.get('point'):
        roots=[i for i,c in enumerate(components) if c.covers(Point(entry['point']))]
    connected=unary_union([components[i] for i in roots])
    status='missing' if entry['status']=='missing' else 'connected' if roots else 'unusable'
    normalized_rooms={uid:shapely.set_precision(p,GRID) for uid,p in rooms.items()}
    room_rows={}
    for uid,p in normalized_rooms.items():
        missing=p.difference(connected).area
        room_rows[uid]=dict(connected_to_entry=missing<=1e-10,unconnected_area_m2=missing,
                           components=[i for i,c in enumerate(components) if p.intersection(c).area>1e-10])
    evidence=dict(schema=VERSION,packet_id=packet['packet_id'],matching_id=packet['matching_id'],
        entry_status=status,entry_components=roots,component_count=len(components),room_connectivity=room_rows,
        verified_opening_ids=accepted,unusable_openings=rejected,verified_contacts=contacts,host_selections=host_selections,
        numerical_policy=dict(grid_m=GRID,contact_tolerance_m=CONTACT,partition_area_residue_m2=area_residue,
            overlay_symmetric_difference_m2=original_floor.symmetric_difference(floor).area,original_submission_preserved=True),
        geometry_source='actual_rooms_walls_and_verified_openings_only',human_radius_used=False,
        components=[mapping(c) for c in components],free_domain=mapping(floor),remaining_barriers=mapping(barriers),
        interpretation='continuous point-connectivity; not human clearance or a sampled visibility graph')
    evidence['topology_id']=digest(evidence)
    return dict(evidence=evidence,floor=floor,barriers=barriers,rooms=normalized_rooms,components=components,entry_components=roots)
