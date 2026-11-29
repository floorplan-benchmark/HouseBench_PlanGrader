"""Primary entry certification in a complete actual opening system; exterior space is used solely to witness crossing the selected entry."""
from shapely.geometry import Polygon,LineString,Point,box
from shapely.ops import nearest_points
from shapely.errors import GEOSException


def _entry_domain(scene, forbidden_ids=()):
    from .navigation import _parts,_union
    occupied=_union([scene.room_floor,scene.walls,*scene._blocked])
    # Enclosed unassigned voids are not exterior; only space outside the actual outer envelope is valid for entry start.
    envelope=_union([Polygon(g.exterior) for g in _parts(occupied)])
    if envelope.is_empty:return None
    bounds=_union([envelope,scene.obstacles]).bounds;pad=4*scene.r+8*scene.tol
    world=box(bounds[0]-pad,bounds[1]-pad,bounds[2]+pad,bounds[3]+pad)
    exterior=world.difference(envelope)
    forbidden=_union([scene._geoms[uid] for uid in forbidden_ids if uid in scene._geoms])
    floor=_union([scene.floor.difference(forbidden),exterior]).difference(scene.obstacles)
    return envelope,world,floor


def check_local_crossing(scene, entry):
    """A local start patch may overlap another wing or an enclosed courtyard."""
    domain=_entry_domain(scene)
    if domain is not None:
        envelope,_,floor=domain
        crossing=LineString(entry['crossing_path'])
        clearance=scene._clearance(crossing,floor)
        if (not envelope.covers(Point(crossing.coords[0])) and envelope.covers(Point(crossing.coords[-1]))
                and clearance>=scene.r):
            return dict(entry,whole_domain_clearance_m=clearance)
    return resolve(scene,dict(id='entry',status='unknown',reason='local_entry_path_not_certified_in_whole_domain',
                              opening_id=entry['opening_id']))


def resolve(scene, original, forbidden_ids=()):
    from .navigation import _parts,_xy
    c=scene.context;oid=original['opening_id'];hosts=scene._opening_hosts.get(oid,[])
    if (c.get('geometry_completeness')!='complete' or c.get('opening_resolution_status')=='partial'
        or c.get('unresolved_opening_observations') or not hosts or scene.pass_uncertainties):return original
    domain=_entry_domain(scene,forbidden_ids)
    if domain is None:return original
    envelope,world,floor=domain
    successes=[];possible_roots=[];computation_error=False;unexamined_host=False
    for conservative in [True,False]:
        centers=scene._center_domain(floor,scene.barriers,conservative)
        indoor,_=scene._domain(forbidden_ids,conservative)
        for host in hosts:
            segment=host['segment'];project=host['project'];world_point=host['world'];sign=host['inside_sign']
            lo,hi=sorted([project(segment.coords[0])[0],project(segment.coords[-1])[0]])
            gate=LineString([world_point(lo,host['outer_v']),world_point(hi,host['outer_v'])])
            if gate.difference(envelope.boundary.buffer(scene.tol)).length>scene.tol:
                unexamined_host=True;continue
            reference=Point(world_point((lo+hi)/2,host['inner_v']+sign*(scene.r*1.1+8*scene.tol)))
            for component in _parts(centers):
                gates=_parts(component.intersection(gate),'LineString')
                if not gates:continue
                outer_parts=_parts(component.difference(envelope))
                inner_parts=_parts(component.intersection(envelope))
                for opening_part in gates:
                    waypoint=opening_part.interpolate(.5,normalized=True)
                    outs=[g for g in outer_parts if g.distance(waypoint)<=scene.tol]
                    ins=[g for g in inner_parts if g.distance(waypoint)<=scene.tol]
                    for inner in ins:
                        targets=_parts(inner.intersection(indoor))
                        if not targets or not outs:continue
                        for target in targets:
                            endpoint=nearest_points(target,reference)[0]
                            if not conservative:
                                possible_roots.append(endpoint);continue
                            outer=sorted(outs,key=lambda g:(g.bounds,g.area))[0]
                            start=outer.representative_point()
                            out_gate=nearest_points(outer,waypoint)[0];in_gate=nearest_points(inner,waypoint)[0]
                            if out_gate.distance(in_gate)>2*scene.tol:continue
                            try:
                                before=scene._mesh_path(outer,start,out_gate)
                                after=scene._mesh_path(inner,in_gate,endpoint)
                                points=before+after
                                crossing=LineString(points)
                                clearance=scene._clearance(crossing,floor)
                            except (RuntimeError,ValueError,GEOSException):
                                computation_error=True;continue
                            if clearance<scene.r:continue
                            successes.append(dict(point=_xy(endpoint),crossing_path=[_xy(p) for p in points],
                                minimum_clearance_m=clearance,gate_segment=list(gate.coords),gate_waypoint=_xy(waypoint),
                                host_unit_id=host['rooms'][0],outside_then_inside=True))
    conservative_indoor,_=scene._domain(forbidden_ids,True);optimistic_indoor,_=scene._domain(forbidden_ids,False)
    # One entry root suffices per actual indoor feasible component; inter-room queries never use the exterior domain.
    if not successes and scene.config.get("unresolved_geometry_witness") and not scene.pass_uncertainties:
        from .numerical_witness import gate_witnesses
        successes.extend(gate_witnesses(scene,hosts,envelope,floor,conservative_indoor))
    roots=[]
    for component in sorted(_parts(conservative_indoor),key=lambda g:g.bounds):
        choices=[r for r in successes if component.covers(Point(r['point']))]
        if choices:roots.append(sorted(choices,key=lambda r:(r['point'],r['crossing_path']))[0])
    unresolved=any(not any(component.covers(Point(r['point'])) for r in roots)
        for component in _parts(optimistic_indoor) if any(component.covers(p) for p in possible_roots))
    evidence=dict(method='selected_primary_outer_gate_complete_free_space',selected_opening_id=oid,
        outside_world_bounds=list(world.bounds),source_geometry_unchanged=True,forbidden_unit_ids=sorted(forbidden_ids),
        other_external_doors_not_entry_seeds=True,indoor_queries_exclude_exterior=True,
        conservative_crossings=roots,optimistic_root_count=len(possible_roots))
    if roots and (unresolved or computation_error) and not unexamined_host and scene.config.get("unresolved_geometry_witness"):
        from .numerical_witness import accounted_entry_components
        proof=accounted_entry_components(scene,hosts,envelope,floor,optimistic_indoor,conservative_indoor,roots)
        if proof:
            evidence["complete_entry_root_certificate"]=proof
            unresolved=False;computation_error=False
    if roots:
        return dict(original,status='pass',reason='actual_primary_entry_roots_certified',point=roots[0]['point'],
                    points=[r['point'] for r in roots],crossing_path=roots[0]['crossing_path'],
                    minimum_clearance_m=min(r['minimum_clearance_m'] for r in roots),
                    unresolved_entry_routes=bool(unresolved or computation_error or unexamined_host),entry_system_evidence=evidence)
    if possible_roots and not computation_error and not unexamined_host and not scene.fail_uncertainties:
        from .critical_clearance import entry_gate_certificate
        proof=entry_gate_certificate(scene,hosts,floor)
        if proof is not None:
            return dict(original,status='fail',reason='entire_primary_gate_has_no_positive_clearance',
                        positive_clearance_certificate=proof,entry_system_evidence=evidence)
    if possible_roots or computation_error or unexamined_host or scene.fail_uncertainties:
        return dict(original,entry_system_evidence=evidence)
    return dict(original,status='fail',reason='complete_primary_gate_cannot_admit_agent',entry_system_evidence=evidence)
