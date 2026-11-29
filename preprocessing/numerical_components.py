"""Interpret only ULP-scale wall-subtraction residues with same-version provenance; never rewrite source geometry or true small parts."""
from copy import deepcopy
import math
from shapely.geometry import shape,Polygon,MultiPolygon,Point,LineString,mapping
from shapely.ops import unary_union
from shapely.errors import GEOSException
from .frozen import digest
from .geometry_rules import require

VERSION='numerical_wall_residue/1.0'
LOCAL_ULPS=8
COORDINATE_ULPS=4
_VALIDATED={}


def parts(g):
    if g.is_empty:return []
    return [g] if g.geom_type=='Polygon' else list(g.geoms) if g.geom_type=='MultiPolygon' else []


def _thin(part,local_span):
    """Bound thickness relative to both local span and raw coordinate ULPs so large coordinate offsets cannot relax the threshold."""
    bounds=part.bounds
    if not bounds or local_span<=0:return None
    width,height=bounds[2]-bounds[0],bounds[3]-bounds[1]
    axis=0 if width<=height else 1
    coord_ulp=max(math.ulp(float(p[axis])) for p in part.exterior.coords)
    tolerance=min(COORDINATE_ULPS*coord_ulp,LOCAL_ULPS*math.ulp(float(local_span)))
    if min(width,height)>tolerance or tolerance<=0:return None
    return dict(thin_axis=axis,axis_extent_m=min(width,height),long_extent_m=max(width,height),
        coordinate_ulp_m=coord_ulp,local_span_m=local_span,local_span_ulp_m=math.ulp(float(local_span)),
        predicate_tolerance_m=tolerance,coordinate_ulps=COORDINATE_ULPS,local_ulps=LOCAL_ULPS)


def _wall_edges(wall):
    return [(a,b) for p in parts(wall) for ring in [p.exterior,*p.interiors]
            for a,b in zip(list(ring.coords),list(ring.coords)[1:]) if a!=b]


def _supported_edge(a,b,wall_edges,tolerance,wall_boundary):
    """Verify full segment coverage via projected wall-edge intervals, avoiding floating-point gaps from ULP-wide buffers."""
    dx,dy=b[0]-a[0],b[1]-a[1];length=math.hypot(dx,dy)
    if length<=tolerance:return wall_boundary.distance(Point(a))<=tolerance and wall_boundary.distance(Point(b))<=tolerance
    ux,uy=dx/length,dy/length;intervals=[]
    for c,d in wall_edges:
        offsets=[abs((p[0]-a[0])*uy-(p[1]-a[1])*ux) for p in (c,d)]
        if max(offsets)>tolerance:continue
        lo,hi=sorted((p[0]-a[0])*ux+(p[1]-a[1])*uy for p in (c,d))
        if hi>=-tolerance and lo<=length+tolerance:intervals.append((max(0.,lo),min(length,hi)))
    covered=0.
    for lo,hi in sorted(intervals):
        if lo>covered+tolerance:return False
        covered=max(covered,hi)
    return covered>=length-tolerance


def _interpret(raw,source):
    geometry=shape(raw) if raw else Polygon();components=parts(geometry)
    if not geometry.is_valid or not components:return None
    centers=[p for value in source.get('centerline_geometries',[]) for p in parts(shape(value))]
    if not centers or any(not p.is_valid for p in centers):return None
    bounds=geometry.bounds
    span=max(bounds[2]-bounds[0],bounds[3]-bounds[1],
             *(max(p.bounds[2]-p.bounds[0],p.bounds[3]-p.bounds[1]) for p in centers))
    candidates={i:proof for i,p in enumerate(components) if (proof:=_thin(p,span)) is not None}
    if not candidates:return None
    if source.get('wall_basis') not in {'generated_wall_standardization/1.0','generated_wall_standardization/1.1'}:return None
    frame=source.get('centerline_frame',{})
    if (frame.get('schema')!='centerline_frame/1.0' or frame.get('source')!='derived_from_generated_geometry'
        or not frame.get('basis') or not isinstance(frame.get('wall_thickness_m'),(int,float))
        or frame['wall_thickness_m']<=0):return None
    wall=shape(source['wall_geometry'])
    if not wall.is_valid or wall.is_empty or not centers or any(not p.is_valid for p in centers):return None
    # Verify the net footprint matches source centerlines minus the same-version wall domain within local floating-point error.
    expected=unary_union(centers).difference(wall)
    operation_tolerance=LOCAL_ULPS*math.ulp(span)
    mismatch=expected.symmetric_difference(geometry)
    operation_area_bound=operation_tolerance*(expected.length+geometry.length+operation_tolerance)
    if mismatch.area>operation_area_bound:return None
    if not expected.buffer(operation_tolerance).covers(geometry) or not geometry.buffer(operation_tolerance).covers(expected):return None
    stable=[i for i in range(len(components)) if i not in candidates]
    accepted=[];records=[];wall_edges=_wall_edges(wall)
    for i,p in enumerate(components):
        row=dict(source_component_index=i,geometry=mapping(p),area_m2=p.area,status='retained_physical_component')
        if i in candidates:
            proof=candidates[i];tol=proof['predicate_tolerance_m']
            source_candidates=[c for c in centers if c.covers(p)]
            shared=[j for j in stable if any(c.covers(components[j]) for c in source_candidates)]
            same_source=bool(shared) if stable else bool(source_candidates)
            coordinates=list(p.exterior.coords)
            probes=[*coordinates,*[((a[0]+b[0])/2,(a[1]+b[1])/2) for a,b in zip(coordinates,coordinates[1:])]]
            max_distance=max(wall.boundary.distance(Point(x)) for x in probes)
            all_on_wall=(not p.interiors and max_distance<=tol and
                         all(_supported_edge(a,b,wall_edges,tol,wall.boundary) for a,b in zip(coordinates,coordinates[1:])))
            proof=dict(proof,same_source_main_component_indices=shared,
                same_connected_source_component=bool(same_source),wall_boundary_max_probe_distance_m=max_distance,
                whole_component_in_wall_boundary_ulp_band=bool(all_on_wall),
                boundary_verification='analytic_collinear_source_segments_cover_each_residue_edge')
            row['numerical_test']=proof
            if same_source and all_on_wall:
                accepted.append(i);row['status']='verified_numerical_wall_boundary_residue'
        records.append(row)
    if not accepted:return None
    # When no resolved main domain exists, never delete all parts: retain identity/source geometry and mark the whole unit numerically degenerate.
    all_degenerate=not stable and len(accepted)==len(components)
    ignored=accepted if stable else []
    if not ignored and not all_degenerate:return None
    retained=[p for i,p in enumerate(components) if i not in ignored]
    physical=retained[0] if len(retained)==1 else MultiPolygon(retained)
    result=dict(schema=VERSION,original_geometry_sha256=digest(raw),original_geometry_preserved=True,
        status='invalid_all_numerically_degenerate' if all_degenerate else 'verified_physical_domain',
        source=deepcopy(source),source_sha256=digest(source),components=records,
        ignored_source_component_indices=ignored,physical_geometry=mapping(physical),
        numerical_operation_check=dict(symmetric_difference_area_m2=mismatch.area,area_error_bound_m2=operation_area_bound,
            predicate_tolerance_m=operation_tolerance,source_centerline_used_only_as_subtraction_provenance=True),
        policy='retain_all_resolved_components; no_design_minimum_area; no_largest_component_selection; no_GT')
    result['evidence_id']=digest(result)
    return result


def attach_unit(unit,generated):
    """Attach verifiable numerical residue evidence without altering unit geometry, raw_geometry, or room matching."""
    if not unit.get('geometry') or unit.get('invalid_reason'):return False
    rooms={r['id']:r for r in generated.get('rooms',[])}
    ids=unit.get('source_room_ids',[unit['id']])
    if any(uid not in rooms or not rooms[uid].get('centerline_geometry') for uid in ids):return False
    wall=generated.get('wall_occupancy',{})
    if not wall.get('geometry'):return False
    source=dict(centerline_frame=deepcopy(generated.get('centerline_frame',{})),
        centerline_geometries=[deepcopy(rooms[uid]['centerline_geometry']) for uid in ids],
        source_room_ids=list(ids),wall_geometry=deepcopy(wall['geometry']),wall_basis=wall.get('basis'))
    try:evidence=_interpret(unit['geometry'],source)
    except (ValueError,TypeError,KeyError,GEOSException):return False
    if evidence is None:return False
    unit['numerical_component_evidence']=evidence
    if evidence['status']=='invalid_all_numerically_degenerate':
        unit['invalid_reason']='numerically_degenerate_generated_unit'
    return True


def validate(unit):
    evidence=unit.get('numerical_component_evidence')
    if evidence is None:return None
    require(isinstance(evidence,dict) and evidence.get('schema')==VERSION,'Invalid numerical wall residue evidence format')
    require(evidence.get('original_geometry_sha256')==digest(unit.get('geometry')),'Source geometry bound to numerical residue evidence has changed')
    ident=evidence.get('evidence_id')
    require(ident==digest({k:v for k,v in evidence.items() if k!='evidence_id'}),'Numerical residue evidence digest mismatch; evidence has been modified')
    if ident not in _VALIDATED:
        regenerated=_interpret(unit.get('geometry'),evidence['source'])
        require(regenerated is not None and digest(regenerated)==digest(evidence),
                'Numerical residue evidence cannot be reproduced from source wall-subtraction provenance')
        _VALIDATED[ident]=True
    return evidence


def physical_geometry(unit):
    """Return physical geometry for derived quality/spatial domains; requirement matching and original drawings continue using unit.geometry."""
    evidence=validate(unit)
    raw=evidence['physical_geometry'] if evidence else unit.get('geometry')
    return shape(raw) if raw else Polygon()


def physical_parts(unit):
    """Preserve original component indices so filtering numerical residue never shifts source mappings."""
    evidence=validate(unit);ignored=set(evidence['ignored_source_component_indices']) if evidence else set()
    raw=shape(unit['geometry']) if unit.get('geometry') else Polygon()
    return [(i,p) for i,p in enumerate(parts(raw)) if i not in ignored]
