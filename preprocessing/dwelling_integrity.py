"""Shared structural-group integrity check for single dwellings; never treats missing doors, accessibility, or ground truth as structural connectivity."""
from copy import deepcopy
from itertools import combinations
from shapely.geometry import Polygon, LineString, mapping, shape
from shapely.ops import unary_union, polygonize
from .frozen import digest
from .geometry_rules import require, adjacent, facing_segments
from .numerical_components import physical_geometry, physical_parts

from .supported_wall_faces import supported_interface

VERSION='dwelling_integrity/1.2'
EPS=1e-6

# Whole-dwelling minimum functional space taxonomy, independent of individual metric target subsets.
CORE_NAMES='living livingroom lounge familyroom dining diningroom kitchen cooking bedroom masterroom secondroom guestroom childroom masterbedroom study studyroom office bathroom bath toilet wc washroom laundry laundryroom ldk livingdining livingkitchen livingdiningkitchen'.split()
ACCESSORY_NAMES='corridor hallway hall foyer entrance entry balcony terrace storage closet walkin wallin utility equipment garage'.split()


def minimum_functional_gate(units,states,excluded,whole_failed,whole_reason):
    core=[];accessory=[];unknown=[];failed=[]
    for u in units:
        uid=u['id']
        if not u.get('applicable',True):continue
        if states[uid]['status'] in {'invalid','conflict'} or uid in excluded:
            failed.append(uid);continue
        keys={''.join(c for c in v.casefold() if c not in ' _-') for v in u.get('functions',[])}
        if states[uid]['status']=='unknown' or not keys or keys-set(CORE_NAMES)-set(ACCESSORY_NAMES):
            unknown.append(uid)
        elif keys&set(CORE_NAMES):core.append(uid)
        else:accessory.append(uid)
    trigger=whole_failed or not unknown and len(core)<=1
    return dict(rule='multiroom_dwelling_minimum_two_complete_functional_units/1.0',
        triggered=bool(trigger),reason=whole_reason if whole_failed else 'fewer_than_two_valid_functional_spaces' if trigger else None,
        valid_room_count=len(core),valid_room_ids=sorted(core),accessory_room_ids=sorted(accessory),
        failed_room_ids=sorted(failed),unknown_room_ids=sorted(unknown),
        applicable_room_count=sum(u.get('applicable',True) for u in units),
        counting_basis='whole_dwelling_not_metric_targets; one_confirmed_composite_counts_once',
        scope='current_multiroom_residential_protocol')


def parts(g):
    if g.is_empty:return []
    if g.geom_type=='Polygon':return [g]
    return [p for child in getattr(g,'geoms',[]) for p in parts(child)]


def check(generated,units,validity,context):
    """Identify a unique main structural body via strict majority of complete valid units; never pick by largest area."""
    states=validity['units'];nodes={};owners={};by_unit={};occupied=[]
    for u in units:
        uid=u['id'];by_unit[uid]=[]
        g=physical_geometry(u)
        occupancy=(states[uid].get('occupancy_evidence') or {}).get('geometry')
        if occupancy:occupied.extend(parts(shape(occupancy)))
        elif g.is_valid:occupied.extend(parts(g))
        if states[uid]['status']!='valid' or not u.get('applicable',True):continue
        for i,p in physical_parts(u):
            cid=f'{uid}:{i}';nodes[cid]=p;owners[cid]=uid;by_unit[uid].append(cid)
    graph={cid:set() for cid in nodes};edges=[];wall_areas=[]
    walls=generated.get('walls',[])
    solid_rows=[*context.get('walls',[]),*(context.get('visual_context') or {}).get('walls',[])]
    if generated.get('wall_occupancy'):solid_rows.append(generated['wall_occupancy'])
    for row in solid_rows:
        if row.get('geometry') and row.get('basis'):
            solid=shape(row['geometry'])
            require(solid.is_valid,'Invalid source wall domain for structural integrity check')
            wall_areas.extend(parts(solid))
    wall_domain=unary_union(wall_areas)
    verified_strips=[]
    wall_support=wall_domain.buffer(EPS) if not wall_domain.is_empty else wall_domain
    from shapely import prepare
    prepare(wall_support)
    for a,b in combinations(nodes,2):
        pa,pb=nodes[a],nodes[b]
        # Require positive shared line interface or floating-point-scale contact; corner touches never bridge disconnected rooms.
        contact=pa.boundary.intersection(pb.boundary).length>EPS
        if not contact and pa.distance(pb)<=EPS:
            contact=pa.boundary.intersection(pb.boundary.buffer(EPS)).length>8*EPS
        basis='actual_shared_interface'
        if not contact:
            ua=next(u for u in units if u['id']==owners[a]);ub=next(u for u in units if u['id']==owners[b])
            pw=[w for w in walls if set(w.get('room_ids',[]))&set(ua['source_room_ids']) and set(w.get('room_ids',[]))&set(ub['source_room_ids'])]
            if pw:
                contact=adjacent(pa,pb,pa,pb,pw,other_rooms=[p for n,p in nodes.items() if n not in {a,b}],bounds_validated=True)
                basis='verified_source_wall_between_net_rooms'
        if not contact and not wall_domain.is_empty:
            for p,u,n,offset,lo,hi in facing_segments(pa,pb,.65):
                strip=Polygon([(p[0]+t*u[0]+d*n[0],p[1]+t*u[1]+d*n[1]) for t,d in [(lo,0),(hi,0),(hi,offset),(lo,offset)]])
                if strip.area>1e-12 and wall_support.covers(strip) and not any(strip.intersection(poly).area>1e-10 for poly in occupied if poly.intersects(strip)):
                    contact=True;basis='actual_wall_footprint_covers_separation';verified_strips.append(strip);break
        witness=None
        if not contact and not wall_support.is_empty and pa.distance(pb)<=.65:
            witness=supported_interface(pa,pb,wall_support,occupied)
            if witness is None:witness=supported_interface(pb,pa,wall_support,occupied)
            if witness:contact=True;basis=witness['basis']
        if contact:
            graph[a].add(b);graph[b].add(a)
            edge=dict(components=[a,b],basis=basis)
            if witness:edge['supported_length_m']=witness['length_m']
            elif basis=='actual_wall_footprint_covers_separation':edge['supported_length_m']=hi-lo
            edges.append(edge)
    incomplete=[]
    for uid,cids in by_unit.items():
        if len(cids)<=1:continue
        seen=set();stack=[cids[0]]
        while stack:
            n=stack.pop()
            if n in seen:continue
            seen.add(n);stack.extend((graph[n]&set(cids))-seen)
        if seen!=set(cids):incomplete.append(uid)
    # Disconnected fragments of the same room cannot bridge through other rooms to become whole, nor serve as structural bridges.
    remaining={n for n in nodes if owners[n] not in incomplete};active=set(remaining);groups=[]
    while remaining:
        seed=min(remaining);seen=set();stack=[seed]
        while stack:
            n=stack.pop()
            if n in seen:continue
            seen.add(n);stack.extend((graph[n]&active)-seen)
        remaining-=seen
        whole=[u for u,cids in by_unit.items() if cids and set(cids)<=seen]
        groups.append(dict(id=f'G{len(groups)+1:03d}',components=sorted(seen),whole_unit_ids=sorted(whole),
                           area=sum(nodes[n].area for n in seen)))
    valid=[u for u,cids in by_unit.items() if cids and u not in incomplete]
    majority=[g for g in groups if len(g['whole_unit_ids'])>len(valid)/2]
    unknown=[u for u,s in states.items() if s['status']=='unknown']
    main=majority[0] if majority else None
    whole_failed=bool(valid) and not main and not unknown
    excluded=sorted(set(valid)-set(main['whole_unit_ids'])) if main else sorted(valid) if whole_failed else []
    if unknown:excluded=[]  # Unknown spaces might bridge current groups; never treat missing data as confirmed detachment.
    excluded=sorted(set(excluded)|set(incomplete))
    # Never fabricate floor area; unassigned voids enclosed by native walls act only as occlusion/enclosure, never outdoor sky.
    occupied_domain=unary_union(occupied)
    structural=generated.get('structural_walls',[])
    linework=[p.boundary for p in occupied]
    for w in structural:
        if w.get('basis') and w.get('geometry'):
            g=shape(w['geometry'])
            linework.append(g.boundary if g.geom_type in {'Polygon','MultiPolygon'} else g)
    closed=list(polygonize(unary_union(linework))) if linework else []
    reference=unary_union([occupied_domain,*closed,*verified_strips,*wall_areas])
    reference=unary_union([Polygon(p.exterior) for p in parts(reference)])
    courtyards=context.get('open_courtyards',[])
    for row in courtyards:
        require(row.get('basis'),'Open courtyards require an explicit basis; never declare unallocated voids as outdoor space')
        court=shape(row['geometry']);require(court.is_valid and not court.is_empty,'Invalid courtyard geometry')
        require(court.intersection(occupied_domain).area<=1e-10,'Open courtyard must not overlap generated rooms')
        reference=reference.difference(court)
    report=dict(schema=VERSION,rule='unique_strict_majority_of_whole_valid_units',
        status='unknown' if unknown else 'failed' if whole_failed else 'partial' if excluded else 'complete',
        whole_dwelling_failed=whole_failed,reason='no_structural_group_contains_strict_majority_of_complete_valid_rooms' if whole_failed else None,
        valid_unit_count=len(valid),groups=groups,edges=edges,main_group_id=main['id'] if main else None,
        excluded_unit_ids=excluded,incomplete_unit_ids=sorted(incomplete),unknown_unit_ids=unknown,coordinate_tolerance_m=EPS,
        reference_enclosure=mapping(reference),unassigned_enclosed_geometry=mapping(reference.difference(occupied_domain)),
        source_geometry_unchanged=True,door_connectivity_used=False,gt_used=False,
        input_geometry_id=digest(dict(rooms=generated['rooms'],walls=walls,solid_wall_evidence=solid_rows,structural_walls=structural,open_courtyards=courtyards)),
        interpretation='single dwelling structure; not accessibility; closed unassigned faces never become rooms')
    numerical={u['id']:dict(evidence_id=u['numerical_component_evidence']['evidence_id'],
        ignored_source_component_indices=u['numerical_component_evidence']['ignored_source_component_indices'],
        original_component_count=len(u['numerical_component_evidence']['components']))
        for u in units if u.get('numerical_component_evidence')}
    if numerical:report['numerical_component_interpretations']=numerical
    report['quality_gate']=minimum_functional_gate(units,states,excluded,whole_failed,report['reason'])
    report['report_id']=digest(report)
    return report


def validate(packet):
    r=packet.get('dwelling_integrity')
    require(isinstance(r,dict) and r.get('schema')==VERSION,'Missing current dwelling_integrity report; re-run preprocessing from the same unified inputs while preserving matching_id')
    require(r.get('report_id')==digest({k:v for k,v in r.items() if k!='report_id'}),'dwelling_integrity report digest mismatch')
    require(set(r['excluded_unit_ids'])<=set(packet['spatial_validity']['units']),'dwelling_integrity references unknown unit IDs')
    require(isinstance(r.get('quality_gate'),dict),'Missing minimum functional space quality_gate; re-run preprocessing')
    return r


def analysis_packet(packet):
    """Return a copy for scoring with detached rooms excluded, without altering frozen raw geometry or spatial validity."""
    r=validate(packet);p=deepcopy(packet)
    for uid in r['excluded_unit_ids']:
        reason='disconnected_room_geometry' if uid in r.get('incomplete_unit_ids',[]) else 'detached_from_supported_dwelling_body'
        p['spatial_validity']['units'][uid].update(status='invalid',layout_invalid_reason=reason)
    return p
