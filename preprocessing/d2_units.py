"""Shared frozen unit and boundary context for D3 (room rationality); reuses existing matching without re-solving or reading model files."""
from copy import deepcopy
from pathlib import Path
import math
from shapely.geometry import LineString, mapping
from shapely.ops import unary_union
from .frozen import digest, input_digests, validate_frozen
from .source_integrity import inspect as inspect_sources,validate_units as validate_source_units
from . import unit_lineage
from .spatial_validity import configuration as validity_configuration
from .geometry_rules import geometry, require, finite
from .numerical_components import attach_unit,physical_geometry
from .storage import read, write_once

VERSION = 'd2_units/1.1'
ROLES = {'internal_autonomous','inherited_outline','virtual','fixed_structure','unknown'}


def line_parts(value):
    if value.is_empty: return []
    if value.geom_type == 'LineString': return [value]
    return [p for g in getattr(value,'geoms',[]) for p in line_parts(g)]


def classified_edges(poly, outline, declarations, default):
    """Split edges only by exact overlap with fixed outline or explicit provenance-backed wall surface correspondence; never substitute proximity for correspondence."""
    remaining = poly.boundary
    result = []
    for declaration in declarations:
        role = declaration['role']; require(role in ROLES,'Unknown boundary role')
        require(bool(declaration.get('basis')),'Boundary declaration must include a non-empty basis')
        g = geometry(declaration['geometry'],'line')
        require(g.difference(poly.boundary).length < 1e-7,'Declared boundary segment does not lie on the actual unit boundary')
        require(g.difference(remaining).length < 1e-7,'Duplicate or conflicting boundary declaration')
        if role == 'inherited_outline':
            require(outline is not None,'Inherited outline edge requires a fixed building outline')
            if g.difference(outline.boundary).length > 1e-7:
                proof = declaration.get('wall_surface_correspondence',{})
                require(all(proof.get(k) for k in ['source_id','direction_verified','coverage_verified']),
                        'Non-coincident inherited edge requires verified wall surface, direction, and coverage correspondence')
                ref=geometry(proof.get('reference_geometry'),'line')
                require(ref.geom_type=='LineString' and len(ref.coords)==2,'Wall surface correspondence must reference a single straight exterior wall segment')
                require(ref.difference(outline.boundary).length<1e-7,'Wall surface reference does not lie on the task outline')
                offset=proof.get('wall_thickness')
                require(finite(offset) and offset>0,'Wall surface correspondence requires a positive finite source wall thickness')
                a,b=list(ref.coords);vx,vy=(b[0]-a[0])/ref.length,(b[1]-a[1])/ref.length
                for part in line_parts(g):
                    for c,d in zip(part.coords,list(part.coords)[1:]):
                        dx,dy=d[0]-c[0],d[1]-c[1];length=math.hypot(dx,dy)
                        require(length==0 or abs(dx*vy-dy*vx)<=length*1e-6,'Inherited edge direction does not match the reference exterior wall segment')
                        for p in [c,d]:
                            along=(p[0]-a[0])*vx+(p[1]-a[1])*vy
                            across=abs((p[0]-a[0])*vy-(p[1]-a[1])*vx)
                            require(-1e-7<=along<=ref.length+1e-7 and across<=offset+1e-7,'Inherited edge extends beyond the reference exterior wall coverage or wall thickness')
        result.append((role,g,declaration['basis']))
        remaining = remaining.difference(g)
    if outline is not None:
        inherited = remaining.intersection(outline.boundary)
        if inherited.length:
            result.append(('inherited_outline',inherited,'exact_overlap_with_fixed_task_outline'))
            remaining = remaining.difference(inherited)
    if not remaining.is_empty: result.append((default,remaining,'declared_boundary_default'))
    edges=[]
    for role,g,basis in result:
        # unary_union deduplicates; simplify(0) removes collinear vertices without changing edge orientation.
        for part in line_parts(unary_union(g)):
            pts=list(part.simplify(0).coords)
            for a,b in zip(pts,pts[1:]):
                if math.dist(a,b)>1e-10:
                    edges.append(dict(id=f'E{len(edges)+1:04d}',role=role,basis=basis,geometry=mapping(LineString([a,b]))))
    return edges


def prepare(req, gen, matching, context, area_ranges=None, validity_config=None):
    validate_frozen(matching,req,gen,area_ranges)
    require(context.get('schema')=='d2_context/1.0','d2_context/1.0 schema is required')
    require(context.get('case_id')==gen['case_id'],'D3 context case_id does not match generated layout')
    require(context.get('coordinates')==gen['coordinates'],'D3 context coordinates/scale do not match generated layout')
    axis=context.get('axis',{})
    require(not axis.get('zones'),'Current protocol only supports a single building axis; multi-zone axes require a protocol extension and must not be silently ignored')
    require(finite(axis.get('phi_rad')) and bool(axis.get('basis')),'Building axis angle phi_rad and basis must be provided')
    origin=axis.get('origin',[0.,0.])
    require(len(origin)==2 and all(finite(x) for x in origin),'Invalid axis origin')
    width=context.get('entry_reference') or {}
    if width:
        require(finite(width.get('width')) and width['width']>0 and width.get('unit')==gen['coordinates']['unit']
            and bool(width.get('basis')) and bool(width.get('source_id')),'entry_reference requires positive finite width, matching unit, basis, and source_id')
    require(context.get('scale_quality') in {'verified','dimension_calibrated','estimated','convention','unknown'},'Missing or invalid scale_quality')
    outline=geometry(context['outline']['geometry']) if context.get('outline') else None
    if outline is not None: require(bool(context['outline'].get('basis')),'Reference outline is missing a non-empty basis')
    rooms={r['id']:r for r in gen['rooms']}
    definitions=context.get('units')
    if definitions is None:
        definitions=[dict(id=k,source_room_ids=[k],functions=[r['type']],role='room',applicable=True) for k,r in rooms.items()]
    require(isinstance(definitions,list),'units must be a list')
    seen=set(); ids=set(); units=[]
    default=context.get('boundary_default','unknown')
    require(default in {'internal_autonomous','unknown'},'boundary_default must be internal_autonomous or unknown')
    require(default=='unknown' or bool(context.get('boundary_default_basis')),'internal_autonomous default boundary requires an explicit boundary_default_basis')
    for spec in definitions:
        uid=spec['id']; sources=spec['source_room_ids']
        require(isinstance(uid,str) and uid and uid not in ids and not any(c in uid for c in '/\\:'),'Unit ID is duplicated or invalid')
        require(sources and len(set(sources))==len(sources) and set(sources)<=set(rooms) and not seen.intersection(sources),'Unit source_room_ids are missing, duplicated, or reference unknown rooms')
        seen.update(sources); ids.add(uid)
        require(isinstance(spec.get('applicable'),bool),'Unit applicability must be declared as a boolean')
        if not spec['applicable']:
            require(spec.get('role')=='excluded_accessory' and bool(spec.get('exclusion_basis')),'Excluded units are allowed only for protocol-backed excluded_accessory regions with exclusion_basis')
        if len(sources)>1:
            require(spec.get('merge_reason')=='auxiliary_split' and bool(spec.get('merge_basis')),'Merging multiple source rooms is allowed only for auxiliary_split with merge_basis')
        raw=[deepcopy(rooms[k]['geometry']) for k in sources]
        poly,source_report=inspect_sources(raw,sources,gen['coordinates'],validity_config)
        invalid=bool(source_report['invalid_reason'])
        obstacle_rows=spec.get('fixed_obstacles',[])
        declarations=deepcopy(spec.get('boundary_segments',[]))
        if poly is not None and not poly.is_empty and obstacle_rows:
            require(all(r.get('basis') for r in obstacle_rows),'Each fixed obstacle requires a non-empty basis')
            obstacles=unary_union([geometry(r['geometry']) for r in obstacle_rows])
            require(obstacles.difference(poly).area<1e-8,'Fixed obstacle extends outside the evaluation unit')
            poly=poly.difference(obstacles)
            obstacle_edges=poly.boundary.intersection(obstacles.boundary)
            if obstacle_edges.length:
                declarations.append(dict(role='fixed_structure',geometry=mapping(obstacle_edges),
                                         basis='explicit_fixed_obstacles_with_source_basis'))
        invalid_reason=source_report['invalid_reason']
        functions=spec.get('functions')
        require(isinstance(functions,list) and functions and all(isinstance(x,str) and x for x in functions),'Unit functions must be a non-empty list of non-empty strings')
        unit=dict(id=uid,source_room_ids=sources,functions=functions,role=spec.get('role','room'),
                  applicable=spec['applicable'],geometry=None if poly is None else mapping(poly),
                  raw_geometry=raw,source_integrity=source_report,invalid_reason=invalid_reason,
                  subordinate_regions=deepcopy(spec.get('subordinate_regions',[])),fixed_obstacles=deepcopy(obstacle_rows),
                  known_openings=deepcopy(spec.get('known_openings',[])),capacity=spec.get('capacity'),
                  edges=[] if invalid_reason else classified_edges(poly,outline,declarations,default))
        if 'attributes' in spec:
            require(isinstance(spec['attributes'],dict),'Unit attributes must be a dictionary')
            unit['attributes']=deepcopy(spec['attributes'])
        if not unit['applicable']: unit['exclusion_basis']=spec['exclusion_basis']
        if attach_unit(unit,gen):
            unit['edges']=[] if unit.get('invalid_reason') else classified_edges(physical_geometry(unit),outline,declarations,default)
        units.append(unit)
    require(seen==set(rooms),'All generated rooms must be included in unit definitions, including extra rooms and empty instances')
    lineage=unit_lineage.build(units)
    scope=unit_lineage.spatial_context(context.get('spatial_context'),lineage)
    packet=dict(unit_lineage=lineage,schema=VERSION,case_id=gen['case_id'],matching_id=matching['matching_id'],
                input_digests=input_digests(req,gen,area_ranges),context_sha256=digest(context),
                coordinates=deepcopy(gen['coordinates']),axis=dict(phi_rad=axis['phi_rad'],origin=origin,basis=axis['basis']),
                entry_reference=deepcopy(width),outline=deepcopy(context.get('outline')),scale_quality=context['scale_quality'],
                spatial_context=scope,source_validity_config=validity_configuration(validity_config,gen['coordinates']),
                units=units)
    from .unresolved_openings import attach
    attach(packet, gen, context)
    packet['packet_id']=digest(packet)
    return packet


def validate(packet):
    from .unresolved_openings import validate_packet
    validate_packet(packet)
    require(packet.get('schema')==VERSION and packet.get('matching_id'),'Missing frozen D3 units packet or matching_id')
    validate_source_units(packet['units'],packet['coordinates'],packet.get('source_validity_config'))
    if packet.get('unit_lineage'):unit_lineage.validate(packet['unit_lineage'],packet['units'])
    require(packet.get('packet_id')==digest({k:v for k,v in packet.items() if k!='packet_id'}),'Frozen D3 units packet has been modified')


def main():
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['requirements','generated','matching','context','output']: p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--area-ranges',type=Path)
    a=p.parse_args()
    result=prepare(read(a.requirements),read(a.generated),read(a.matching),read(a.context),read(a.area_ranges) if a.area_ranges else None)
    require(a.output.resolve() not in {x.resolve() for x in [a.requirements,a.generated,a.matching,a.context,a.area_ranges] if x},'Output path must not overwrite an input file')
    write_once(a.output,result)


if __name__=='__main__': main()
