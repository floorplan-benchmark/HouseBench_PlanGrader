"""Construct planar evaluation partitions strictly within same-side wall evidence; never fills source voids or uses GT to repair predictions."""
from itertools import combinations
from collections import Counter
import math
import numpy as np
import shapely
from shapely.geometry import Polygon,LineString,Point,GeometryCollection,mapping
from shapely.ops import unary_union,polygonize,nearest_points
from preprocessing.wall_interfaces import resolve_wall_interfaces
from preprocessing.geometry_rules import visible_intervals
from .contracts import adjacency_data
from .rendering import original_linework


def _parts(g,kind):
    if g is None or g.is_empty:return
    if g.geom_type==kind:yield g
    elif hasattr(g,'geoms'):
        for v in g.geoms:yield from _parts(v,kind)


def _lines(items):
    return unary_union([g for item in items for g in _parts(item,'LineString')])


def _area_components(geometry,audit,stage):
    """Project boolean wall-domain results onto polygon area components, recording zero-area line/point residue as evidence."""
    if geometry.geom_type in {'Polygon','MultiPolygon'}:return geometry
    polygons=list(_parts(geometry,'Polygon'))
    result=unary_union(polygons) if polygons else Polygon()
    residual=[part for kind in ('LineString','LinearRing','Point') for part in _parts(geometry,kind)]
    audit.append(dict(stage=stage,input_geometry_type=geometry.geom_type,
        retained_area_components=len(polygons),retained_area_m2=result.area,
        zero_area_residue_types=dict(Counter(part.geom_type for part in residual)),
        zero_area_residue=[mapping(part) for part in residual],
        policy='all_polygon_components_for_wall_area_only; lower_dimensional_boolean_residue_kept_as_evidence',
        original_room_geometry_modified=False,original_submitted_linework_modified=False))
    return result


def _overlay(operation,left,right,grid,audit,stage):
    """Retry failed wall-domain boolean overlays on the frozen precision grid without modifying original rooms."""
    if not left.is_valid or not right.is_valid:
        raise ValueError('Invalid input geometry for wall-domain boolean operation: '+stage)
    function=getattr(shapely,operation)
    try:
        result=function(left,right)
        if result.is_valid:return result
        reason='GEOS_returned_invalid_intermediate'
    except shapely.errors.GEOSException:
        reason='GEOS_overlay_exception'
    result=function(left,right,grid_size=grid)
    if not result.is_valid:raise ValueError('Wall-domain boolean operation remains invalid at frozen precision: '+stage)
    audit.append(dict(stage=stage,operation=operation,reason=reason,
        policy='retry_original_valid_operands_at_frozen_network_precision',grid_size_m=grid,
        original_room_geometry_modified=False,result_area_m2=result.area))
    return result


def _source_holes(rooms):
    result=[]
    for room in rooms:
        for part in _parts(room,'Polygon'):
            result.extend(Polygon(ring) for ring in part.interiors)
    return unary_union(result)


def _inside_rooms(line,rooms):
    """Compute portions of a line strictly inside any individual room (shared edges lie inside the union but not inside any room interior)."""
    return _lines([line.intersection(poly).difference(poly.boundary) for poly in rooms])


def _shared(shapes,area_tolerance):
    records=[]
    for a,b in combinations(sorted(shapes),2):
        if shapes[a].intersection(shapes[b]).area>area_tolerance:continue
        line=shapes[a].boundary.intersection(shapes[b].boundary)
        for uid,poly in shapes.items():
            # Intersection with an already-empty line is always empty; some GEOS precision models assert on empty LineString overlays.
            # Skipping this identity operation preserves source coordinates, precision, and all positive-length shared edges.
            if line.is_empty:break
            if uid not in {a,b}:line=line.difference(line.intersection(poly).difference(poly.boundary))
        line=_lines([line])
        if line.length>1e-9:records.append(dict(room_ids=[a,b],basis='normalized_instance_interface',length_m=line.length,geometry=mapping(line)))
    return records


def _intersection(a,b,eps_a,eps_b):
    p=np.asarray(a['start'],float);q=np.asarray(b['start'],float)
    u=np.asarray(a['end'],float)-p;v=np.asarray(b['end'],float)-q
    la,lb=np.linalg.norm(u),np.linalg.norm(v);u=u/la;v=v/lb
    det=u[0]*v[1]-u[1]*v[0]
    if abs(det)<1e-8:return None
    d=q-p;t=(d[0]*v[1]-d[1]*v[0])/det;s=(d[0]*u[1]-d[1]*u[0])/det
    if -eps_a<=t<=la+eps_a and -eps_b<=s<=lb+eps_b:return Point(p+t*u)
    return None


def _long_strip(source,q,radius,half):
    a=np.array(source['start']);b=np.array(source['end']);u=(b-a)/np.linalg.norm(b-a)
    v=np.array(q.coords[0]);return LineString([v-u*radius,v+u*radius]).buffer(half,cap_style=2,join_style=2)


def build(checked,p):
    active,walls,bounds=adjacency_data(checked);cfg=p['evaluation_representation']
    raw={uid:r['shape'] for uid,r in active.items()};original=unary_union(list(raw.values()))
    valid={uid:r['shape'] for uid,r in active.items() if not r.get('interpretation')}
    source=checked['source'].get('wall_source_segments',walls)
    resolved,audit=resolve_wall_interfaces({uid:r['raw_shape'] for uid,r in checked['units'].items()},source,
        evidence_tolerance_m=cfg['wall_evidence_tolerance_m'],max_gap_m=cfg['max_supported_wall_gap_m'])
    axes=[];bands=[];nodes=[];rejected=[];eps=cfg['wall_evidence_tolerance_m'];boolean_residue=[]
    # Protect both original room holes and internal voids of the original union without removing rooms occupying holes.
    protected=_area_components(unary_union([_source_holes(list(raw.values())),_source_holes([original])]).difference(original),boolean_residue,'protected_source_voids')
    exact=_shared(valid,p['overlap_area_tolerance']);axes.extend(shapely.geometry.shape(r['geometry']) for r in exact)
    supports=[];completions=[];owner_bands={uid:[] for uid in raw}
    from .representation import _facing
    for item in audit['source_segments']:
        pieces=[]
        # Physical wall segments may be broken by doorways while room partitioning continues along the verified wall axis.
        # Completion is restricted to unblocked facing net-boundary intervals between the same room pair, never arbitrary void space.
        for e in item['evidence']:
            aid,bid=e['room_ids'];observed=LineString([e['start'],e['end']])
            for start,u,n,off,lo,hi in _facing(valid[aid],valid[bid],cfg['max_supported_wall_gap_m']):
                lateral=(item['start'][0]-start[0])*n[0]+(item['start'][1]-start[1])*n[1]
                if abs(abs(off)-item['thickness'])>eps:continue
                if item.get('surface_geometry') is None and abs(lateral-off/2)>eps:continue
                if not min(0,off)-1e-10<=lateral<=max(0,off)+1e-10:continue
                wall_u=np.asarray(item['end'])-np.asarray(item['start'])
                if abs(u[0]*wall_u[1]-u[1]*wall_u[0])>1e-8*np.linalg.norm(wall_u):continue
                for left,right in visible_intervals(start,u,n,off,lo,hi,list(raw.values())):
                    pt=lambda t:(start[0]+u[0]*t+n[0]*lateral,start[1]+u[1]*t+n[1]*lateral)
                    full=LineString([pt(left),pt(right)])
                    if full.intersection(observed.buffer(1e-8,cap_style=2)).length<=1e-8:continue
                    pieces.append(full)
                    edge=lambda t,d:(start[0]+u[0]*t+n[0]*d,start[1]+u[1]*t+n[1]*d)
                    owner_bands[aid].append(Polygon([edge(left,0),edge(right,0),edge(right,lateral),edge(left,lateral)]))
                    owner_bands[bid].append(Polygon([edge(left,lateral),edge(right,lateral),edge(right,off),edge(left,off)]))
                    completions.append(dict(room_ids=[aid,bid],source_index=item['source_index'],geometry=mapping(full),basis='continuous_unblocked_room_interface_on_verified_wall_axis'))
        if not pieces:pieces=[LineString([e['start'],e['end']]) for e in item['evidence']]
        line=_lines(pieces)
        # Cover the true wall strip using observed net-boundary gap and axis offset to avoid sliver gaps from nominal thickness rounding.
        half=max(e['gap_m']/2+e['center_offset_m'] for e in item['evidence'])
        axes.extend(pieces);bands.extend(x.buffer(half,cap_style=2,join_style=2) for x in pieces)
        supports.append(dict(source=item,line=line,half=half))
    # Collapse verified interior stub walls inside a single room into lines instead of dropping them as unknown gaps.
    from .wall_surfaces import interior_stubs
    stub_bands,stub_records=interior_stubs(valid,checked['source'].get('wall_surfaces',[]),
        eps=eps,max_gap=cfg['max_supported_wall_gap_m'],blockers=raw,
        wall_occupancy=checked['source'].get('wall_occupancy'))
    for uid,strip in stub_bands:
        bands.append(strip);owner_bands[uid].append(strip)
    # Exact or rounded shared boundaries without explicit wall records also form partitions; rounding is capped at 2 mm with occlusion checks.
    for aid,bid in combinations(sorted(valid),2):
        a,b=valid[aid],valid[bid]
        if a.intersection(b).area>p['overlap_area_tolerance']:continue
        for start,u,n,off,lo,hi in _facing(a,b,cfg['coordinate_gap_tolerance_m']):
            for left,right in visible_intervals(start,u,n,off,lo,hi,list(raw.values())):
                pt=lambda t,d:(start[0]+u[0]*t+n[0]*d,start[1]+u[1]*t+n[1]*d)
                line=LineString([pt(left,off/2),pt(right,off/2)])
                axes.append(line);bands.append(Polygon([pt(left,0),pt(right,0),pt(right,off),pt(left,off)]))
                owner_bands[aid].append(Polygon([pt(left,0),pt(right,0),pt(right,off/2),pt(left,off/2)]))
                owner_bands[bid].append(Polygon([pt(left,off/2),pt(right,off/2),pt(right,off),pt(left,off)]))
    bridges=[]
    for index in audit['unsupported_source_indices']:
        row=source[index];line=LineString([row['start'],row['end']])
        if line.length>cfg['max_supported_wall_gap_m'] or not 0<row['thickness']<=cfg['max_supported_wall_gap_m']:continue
        anchors=[]
        for point in [Point(row['start']),Point(row['end'])]:
            anchors.append([s for s in supports if LineString([s['source']['start'],s['source']['end']]).distance(point)<=eps])
        if not anchors[0] or not anchors[1] or not any(a is not b for a in anchors[0] for b in anchors[1]):continue
        if _inside_rooms(line,raw.values()).length>1e-8 or line.intersection(protected).length>1e-8:continue
        half=max(row['thickness']/2,*(s['half'] for s in anchors[0]+anchors[1]))
        item=dict(row,source_index=index,evidence=[])
        supports.append(dict(source=item,line=line,half=half));axes.append(line);bands.append(line.buffer(half,cap_style=2,join_style=2))
        bridges.append(dict(source_index=index,geometry=mapping(line),half_width_m=half,basis='short_declared_connector_between_verified_carriers'))
    # Connect exact shared-boundary endpoints to wall centerlines so added wall strips do not create bypass gaps between rooms.
    for number,record in enumerate(exact):
        for part in _parts(shapely.geometry.shape(record['geometry']),'LineString'):
            for start,end in zip(part.coords,list(part.coords)[1:]):
                supports.append(dict(source=dict(start=start,end=end,source_index='shared:'+str(number)),line=LineString([start,end]),half=0.))
    for a,b in combinations(supports,2):
        if not a['half'] and not b['half']:continue
        q=_intersection(a['source'],b['source'],b['half']+eps,a['half']+eps)
        if q is None:continue
        if a['line'].distance(q)>b['half']+eps or b['line'].distance(q)>a['half']+eps:continue
        links=[]
        for row,other in [(a,b),(b,a)]:
            # T/X junctions can have segments on both sides; connect all qualifying pieces rather than only the single globally nearest endpoint.
            for piece in _parts(row['line'],'LineString'):
                near=nearest_points(piece,q)[0];distance=near.distance(q)
                if 1e-10<distance<=other['half']+eps:links.append((LineString([near,q]),row['half']))
        if any(_inside_rooms(line,raw.values()).length>1e-8 or line.intersection(protected).length>1e-8 for line,_ in links):
            rejected.append(dict(point=mapping(q),reason='connector_crosses_original_occupancy_or_void'));continue
        radius=2*max(a['half'],b['half'])+eps
        patch=_long_strip(a['source'],q,radius,a['half']).intersection(_long_strip(b['source'],q,radius,b['half'])) if a['half'] and b['half'] else GeometryCollection()
        patch=patch.intersection(q.buffer(radius,cap_style=3))
        # Split junction patches with full axes; connecting only to the intersection point leaves bypass gaps at end caps.
        for row in [a,b]:
            v=np.asarray(row['source']['end'])-np.asarray(row['source']['start']);v=v/np.linalg.norm(v)
            center=np.asarray(q.coords[0]);axis=LineString([center-radius*v,center+radius*v]).intersection(patch)
            axis=axis.difference(_inside_rooms(axis,raw.values())).difference(protected)
            axes.extend(_parts(axis,'LineString'))
        axes.extend(line for line,_ in links);bands.extend(line.buffer(half,cap_style=2,join_style=2) for line,half in links);bands.append(patch)
        nodes.append(dict(point=mapping(q),source_indices=[a['source']['source_index'],b['source']['source_index']],patch=mapping(patch)))
    grid=cfg['network_precision_m']
    def subtract(value,stage):
        value=_overlay('difference',value,original,grid,boolean_residue,stage+':rooms')
        return _overlay('difference',value,protected,grid,boolean_residue,stage+':voids')
    allowed=_area_components(subtract(unary_union(bands),'permitted_wall_domain'),boolean_residue,'permitted_wall_domain')
    domain=original.union(allowed)
    # Exact shared boundaries at doorways can be offset from the wall centerline by half a wall width; bridge locally along the side.
    transitions=[]
    for a,b in combinations(supports,2):
        if (a['half']==0)==(b['half']==0):continue
        plain,wall=(a,b) if a['half']==0 else (b,a)
        for part in _parts(plain['line'],'LineString'):
            for coord in [part.coords[0],part.coords[-1]]:
                point=Point(coord);near=nearest_points(wall['line'],point)[0];distance=point.distance(near)
                if not 1e-9<distance<=wall['half']+eps:continue
                link=LineString([point,near])
                if link.difference(domain.buffer(1e-9)).length>1e-8 or _inside_rooms(link,raw.values()).length>1e-8:continue
                axes.append(link);transitions.append(mapping(link))
    # Fill only newly enclosed junction cores that lie strictly inside declared physical wall footprints.
    # Original closed voids are excluded by protected; never fill pre-existing missing rooms or room holes as wall cores.
    physical=[]
    for row in source:
        thickness=row['thickness']
        if 0<thickness<=cfg['max_supported_wall_gap_m']:
            physical.append(LineString([row['start'],row['end']]).buffer(thickness/2+eps,cap_style=3,join_style=2))
    footprint=unary_union(physical);cores=[]
    for hole in _parts(_source_holes([shapely.set_precision(domain,cfg['network_precision_m'])]).difference(protected),'Polygon'):
        if hole.area>1e-8 and hole.difference(footprint).area<=1e-8:
            cores.append(hole)
            for row in source:
                line=LineString([row['start'],row['end']]);extension=line.intersection(hole.buffer(eps))
                axes.extend(_parts(extension,'LineString'))
    if cores:
        allowed=_area_components(allowed.union(unary_union(cores)).difference(original).difference(protected),boolean_residue,'physical_wall_cores');domain=original.union(allowed)
    # Identify only wall-scale cores newly induced by centerline normalization, never pre-existing holes in the source geometry.
    local_cores=[];core_audit=[];radius_cap=cfg['max_induced_core_radius_m']
    for hole in _parts(_source_holes([shapely.set_precision(domain,cfg['network_precision_m'])]).difference(protected),'Polygon'):
        if hole.area<=1e-8:continue
        nearby=[s for s in supports if s['half']>0 and s['line'].distance(hole)<=radius_cap]
        inner_sources=[(i,w) for i,w in enumerate(source) if 0<w['thickness']<=cfg['max_supported_wall_gap_m']
            and hole.covers(LineString([w['start'],w['end']]))]
        thicknesses=[s['source'].get('thickness',2*s['half']) for s in nearby]+[w['thickness'] for _,w in inner_sources]
        radius=min(radius_cap,max(thicknesses,default=0.)+eps)
        neighbors=[uid for uid,poly in raw.items() if poly.distance(hole)<=radius]
        if len(neighbors)<2 or not thicknesses or hole.difference(original.buffer(radius,quad_segs=32)).area>1e-8:continue
        local_cores.append(hole);core_audit.append(dict(geometry=mapping(hole),area_m2=hole.area,radius_m=radius,
            neighbor_room_ids=neighbors,in_hole_source_scale_indices=[i for i,_ in inner_sources],
            basis='conversion_induced_wall_scale_core_not_source_hole'))
    if local_cores:
        core_union=unary_union(local_cores)
        allowed=_area_components(subtract(allowed.union(core_union),'induced_wall_cores'),boolean_residue,'induced_wall_cores');domain=original.union(allowed)
        for w in source:axes.extend(_parts(LineString([w['start'],w['end']]).intersection(core_union),'LineString'))
    grid=cfg['network_precision_m'];seed_tol=cfg['seed_area_tolerance_m2']
    # Subdivide only the admitted wall-addition domain so interior room paths cannot bypass wall ends and merge room seeds.
    lattice=shapely.set_precision(allowed,grid)
    network=shapely.set_precision(_lines([lattice.boundary,*axes]),grid)
    faces=list(polygonize(unary_union(network)));additions={uid:[] for uid in raw};face_records=[];ambiguous=[];allocations=[]
    owner_support={uid:subtract(unary_union(v),'owner_support:'+uid) for uid,v in owner_bands.items()}
    for face in faces:
        part=_area_components(face.intersection(lattice),boolean_residue,'planar_face_intersection')
        if part.area<=seed_tol:continue
        extra=_area_components(subtract(_overlay('intersection',part,allowed,grid,boolean_residue,'wall_face_intersection'),'wall_face_allocation'),boolean_residue,'wall_face_allocation')
        strong=[uid for uid,poly in owner_support.items() if part.intersection(poly).area>seed_tol]
        seeds=strong if strong else [uid for uid,poly in raw.items() if part.boundary.intersection(poly.buffer(grid*2)).length>1e-7]
        if len(seeds)==1:
            if extra.area>1e-12:additions[seeds[0]].append(extra)
            face_records.append(dict(room_id=seeds[0],area_m2=part.area,added_area_m2=extra.area))
        elif extra.area>seed_tol:
            from .wall_allocation import allocate_face
            choices={uid:raw[uid] for uid in seeds} if seeds else raw
            assigned,allocation=allocate_face(extra,choices,sample_step_m=cfg['allocation_sample_step_m'],
                search_radius_m=radius_cap,max_sites=cfg['max_allocation_sites'])
            allocations.append(dict(**allocation,area_m2=extra.area,geometry=mapping(extra),initial_room_ids=seeds))
            for uid,patch in assigned.items():additions[uid].append(patch)
            if not assigned:ambiguous.append(dict(room_ids=seeds,area_m2=extra.area,geometry=mapping(extra)))
    shapes={}
    for uid,poly in raw.items():
        if not additions[uid]:shapes[uid]=poly;continue
        combined=unary_union([poly,*additions[uid]])
        # Eliminate sub-nanometer open cracks left by boolean operations that have near-zero area but render as spurious walls.
        # Snap only the evaluation copy to the frozen grid, then union back with original occupancy and subtract protected voids.
        snapped=shapely.set_precision(combined,grid)
        extra=_area_components(subtract(shapely.set_precision(snapped,0),'normalized_room_wall_addition:'+uid),boolean_residue,'normalized_room_wall_addition:'+uid)
        shapes[uid]=_area_components(_overlay('union',poly,extra,grid,boolean_residue,'normalized_room_union:'+uid),boolean_residue,'normalized_room_area:'+uid)
    # The precision grid must not alter input occupancy or introduce new overlaps; leave unassignable wall regions as traceable voids.
    records=_shared({uid:poly for uid,poly in shapes.items() if uid in valid},p['overlap_area_tolerance'])
    partition=_lines([shapely.geometry.shape(r['geometry']) for r in records])
    stub_lines=[]
    for record in stub_records:
        uid=record['room_id'];source_axis=shapely.geometry.shape(record['source_axis'])
        verified=shapely.geometry.shape(record['verified_axis'])
        # Extend only original wall lines connected to the verified portion and remaining inside the evaluated room; do not draw exterior walls indoors.
        for part in _parts(source_axis.intersection(shapes[uid]),'LineString'):
            if part.distance(verified)<=eps:stub_lines.append(part)
    boundaries=_lines([original_linework(active[uid]) if active[uid].get('interpretation') else poly.boundary for uid,poly in shapes.items()]+stub_lines)
    empty=_lines([original_linework(r) for uid,r in checked['units'].items() if uid not in active])
    final_union=unary_union(list(shapes.values()));new_void=_source_holes([final_union]).difference(_source_holes([original]))
    evidence=dict(policy=cfg['policy'],evaluation_only=True,source_geometry_modified=False,
        boolean_residue_evidence=boolean_residue,
        wall_association=audit,resolved_walls=resolved,verified_interfaces=records,
        single_room_wall_stubs=stub_records,stub_line_geometry=mapping(_lines(stub_lines)),
        interface_completion=completions,
        junction_nodes=nodes,short_connector_walls=bridges,shared_boundary_transitions=transitions,
        verified_wall_cores=[mapping(v) for v in cores],rejected_junctions=rejected,ambiguous_faces=ambiguous,
        induced_wall_cores=core_audit,local_face_allocations=allocations,
        permitted_addition_area_m2=allowed.area,unassigned_permitted_area_m2=allowed.difference(final_union).area,
        new_closed_void_area_m2=new_void.area,protected_source_void_area_m2=protected.area,
        normalized_added_area_m2={uid:max(0.,shapes[uid].area-raw[uid].area) for uid in raw},
        standardized_internal_partition_length_m=partition.length,partition_geometry=mapping(partition),
        normalized_rooms={uid:mapping(poly) for uid,poly in shapes.items()},
        partition_scope='actual_shared_normalized_instance_interfaces_no_exterior_outline',
        normalization_scope='verified_internal_wall_network_planar_cells',unknown_gaps='preserved',
        outer_room_edges='preserved_no_unproven_outer_wall_offset')
    return dict(checked=checked,shapes=shapes,boundaries=boundaries,empty_lines=empty,partitions=partition,evidence=evidence)
