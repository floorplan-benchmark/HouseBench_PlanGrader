"""Additional witnesses for unresolved numerical cases. An optimistic path alone never earns credit."""
import math
from collections import deque
from shapely.geometry import LineString,Point
from shapely.ops import unary_union

def prune(scene,floor,parts):
    keep=[];rejected=[]
    for poly in parts:
        p=poly.representative_point();lo,bot,hi,top=poly.bounds
        diameter=math.hypot(hi-lo,top-bot)
        distance=p.distance(floor.boundary)
        if not scene.barriers.is_empty:distance=min(distance,p.distance(scene.barriers))
        bound=distance+diameter
        if bound < scene.r-1e-10:
            rejected.append(dict(area=poly.area,bounds=list(poly.bounds),witness=list(p.coords[0]),
                distance_to_barrier_m=distance,diameter_upper_bound_m=diameter,clearance_upper_bound_m=bound))
        else:keep.append(poly)
    return keep,rejected

def witness(scene,floor,start,end):
    if scene.pass_uncertainties:return None
    tolerance=64*math.ulp(max(1.,*(abs(v) for v in floor.bounds)))
    limit=scene.r+tolerance
    def certified(g):
        return floor.covers(g) and g.distance(floor.boundary)>limit and (scene.barriers.is_empty or g.distance(scene.barriers)>limit)
    if not certified(start) or not certified(end):return None
    first=start.coords[0];last=end.coords[0];pts=[first,last];seen={first,last}
    for group in scene._opening_hosts.values():
        for h in group:
            axis=h['segment'];a,b=list(axis.coords);L=axis.length
            if L<=0:continue
            nx,ny=(a[1]-b[1])/L,(b[0]-a[0])/L
            mx,my=(a[0]+b[0])/2,(a[1]+b[1])/2
            for offset in (0,.10,-.10,.4,-.4,.7,-.7):
                p=(mx+offset*nx,my+offset*ny)
                if p not in seen and certified(Point(p)):seen.add(p);pts.append(p)
    for g in scene._geoms.values():
        p=g.representative_point()
        if p.coords[0] not in seen and certified(p):seen.add(p.coords[0]);pts.append(p.coords[0])
    todo=deque([0]);parent={0:None}
    while todo and 1 not in parent:
        i=todo.popleft()
        for j in sorted(set(range(len(pts)))-parent.keys(),key=lambda j:math.dist(pts[j],last)):
            line=LineString([pts[i],pts[j]])
            if certified(line):
                todo.append(j);parent[j]=i
                if j==1:break
    if 1 not in parent:return None
    path=[];j=1
    while j is not None:path.append(pts[j]);j=parent[j]
    path.reverse();ls=LineString(path);clearance=scene._clearance(ls,floor)
    if clearance<=limit or not certified(ls):return None
    return dict(status='pass',reason='exact_swept_disk_witness_through_verified_portal_midpoints',
                path=[list(p) for p in path],length=ls.length,minimum_clearance_m=clearance,
                certificate=dict(source_floor_covers_entire_polyline=True,agent_radius_m=scene.r,
                clearance_above_radius_m=clearance-scene.r,roundoff_margin_m=tolerance))
def gate_witnesses(scene,hosts,envelope,floor,indoor):
    from .navigation import _parts
    roots=[]
    for h in hosts:
        project=h['project'];world=h['world'];sgn=h['inside_sign']
        lo,hi=sorted(project(v)[0] for v in h['segment'].coords)
        for t in (.5,.4,.6,.3,.7):
            u=lo+t*(hi-lo);gate=Point(world(u,h['outer_v']))
            if gate.distance(envelope.boundary)>scene.tol:continue
            for depth in (.33,.45,.65,.85,1.1):
                a=Point(world(u,h['outer_v']-sgn*.4));b=Point(world(u,h['inner_v']+sgn*depth))
                if envelope.covers(a) or not envelope.covers(b) or not indoor.covers(b):continue
                path=LineString([a,b]);hit=path.intersection(envelope.boundary)
                if hit.is_empty or not gate.buffer(scene.tol).covers(hit):continue
                clearance=scene._clearance(path,floor)
                if clearance<=scene.r+1e-12:continue
                roots.append(dict(point=list(b.coords[0]),crossing_path=[list(a.coords[0]),list(b.coords[0])],
                    minimum_clearance_m=clearance,gate_waypoint=list(gate.coords[0]),gate_segment=list(h['segment'].coords),
                    host_unit_id=h['rooms'][0],outside_then_inside=True,method='straight_normal_across_actual_primary_gate'))
                break
    return roots

def accounted_entry_components(scene,hosts,envelope,floor,indoor_upper,indoor_lower,roots):
    """Bound every possible indoor root of the selected gate, including alternate hosts."""
    if not roots or scene.fail_uncertainties or scene.pass_uncertainties:return None
    from .navigation import _parts
    upper=_parts(indoor_upper);lower=_parts(indoor_lower)
    gates=[]
    for h in hosts:
        lo,hi=sorted(h['project'](x)[0] for x in h['segment'].coords)
        gate=LineString([h['world'](lo,h['outer_v']),h['world'](hi,h['outer_v'])])
        if not envelope.boundary.buffer(scene.tol).covers(gate):return None
        gates.append(gate)
    possible=scene._center_domain(floor,scene.barriers,False)
    reached=set();interiors=envelope.buffer(scene.tol)
    for part in _parts(possible.intersection(interiors)):
        if not any(part.distance(gate)<=scene.tol for gate in gates):continue
        reached.update(i for i,comp in enumerate(upper) if comp.distance(part)<=scene.tol)
    if not reached:return None
    records=[]
    for i in sorted(reached):
        comp=upper[i]
        sub=[j for j,p in enumerate(lower) if p.intersects(comp)]
        if len(sub)!=1:return None
        proven=[row for row in roots if lower[sub[0]].covers(Point(row['point'])) and comp.covers(Point(row['point']))]
        if not proven:return None
        records.append(dict(optimistic_indoor_component=i,unique_conservative_indoor_component=sub[0],certified_crossing_endpoint=proven[0]['point']))
    return dict(method='all_gate_reachable_upper_components_have_one_witnessed_inner_component',
        positive_clearance_m=scene.r,gates=[list(g.coords) for g in gates],upper_component_count=len(upper),regions=records)


def target_component_certificate(scene,floor,solid,possible):
    """Match the conservative regions to a tighter certified upper bound on exact disk centres."""
    from shapely.geometry import box
    from .navigation import _parts
    from .critical_clearance import arrangement,LATTICE
    from preprocessing.frozen import digest
    if not solid or not possible or len(solid)==len(possible):
        return None
    proof=arrangement(floor,scene.barriers,scene.r)
    if proof is None:
        return None
    rectangles=proof[-1]
    obstacles=unary_union([box(*(row/LATTICE)) for row in rectangles])
    upper=_parts(unary_union(possible).difference(obstacles))
    if len(upper)!=len(solid):
        return None
    assignments=[]
    for region in upper:
        hits=[i for i,g in enumerate(solid) if region.intersection(g).area>0]
        if len(hits)!=1:
            return None
        assignments.append(hits[0])
    if set(assignments)!=set(range(len(solid))):
        return None
    combined=unary_union(upper)
    if any(g.difference(combined).area>0 for g in solid):
        return None
    certificate=dict(method="conservative_upper_component_bijection_with_certified_inscribed_obstacles",
        conservative_components=len(solid),original_optimistic_components=len(possible),
        certified_upper_components=len(upper),assignment=assignments,
        forbidden_rectangle_sha256=digest(rectangles.tolist()),source_certificate=proof[3],
        source_geometry_unchanged=True,agent_radius_m=scene.r)
    return upper,certificate

