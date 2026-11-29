"""Build reference 2.5D analysis geometry from unified metric actual geometry; never moves openings, fabricates rooms, or reads GT."""
from copy import deepcopy
from math import hypot

from shapely.geometry import LineString, Point, Polygon, mapping, shape
from shapely.ops import unary_union,polygonize

from preprocessing.environment_units import validate
from .apertures import dimensions
from .room_rules import LIGHT_FUNCTIONS,WINDOW_RATIO_SCOPE,VENTILATION_RATIOS
from preprocessing.frozen import digest
from preprocessing.occupancy import RULE as OCCUPANCY_RULE, from_raw as occupancy_from_raw
from preprocessing.aperture_interfaces import validate_aperture, unusable_opening_evidence
from preprocessing import numerical_components
from preprocessing import unit_lineage
from preprocessing.aperture_eligibility import select as eligible_aperture

VERSION = 'd6_geometry/4.1-closed-entry-window-overlap-exclusion'
EPS = 1e-7  # Absorbs floating-point roundoff only; never shifts openings by pixel or drawn wall width.
LIGHT = set(LIGHT_FUNCTIONS)
VENT = set(VENTILATION_RATIOS)
ALIASES = dict(MasterRoom='Bedroom', ChildRoom='Bedroom', SecondRoom='Bedroom', GuestRoom='Bedroom',
               MasterBedroom='Bedroom', LivingDining='LivingRoom', LivingDiningKitchen='LivingRoom',
               LDK='LivingRoom', Living='LivingRoom', Dining='DiningRoom', Study='StudyRoom',
               Bath='Bathroom', WC='Toilet', LaundryRoom='Laundry', Stairs='Staircase', Stair='Staircase')
KNOWN_FUNCTIONS = LIGHT | VENT | {'Balcony', 'Storage', 'Equipment', 'Utility', 'Garage', 'Closet'}


def _function_key(value):
    return ''.join(c for c in value.casefold() if c not in ' _-')


FUNCTION_NAMES = {_function_key(name): name for name in KNOWN_FUNCTIONS}
FUNCTION_NAMES.update({_function_key(name): target for name, target in ALIASES.items()})
FUNCTION_NAMES["unknown"] = "Unknown"  # no inferred use or lighting demand
FUNCTION_NAMES["other"] = "Unknown"  # unclassified space without inferred lighting/ventilation demand


def _functions(values):
    unknown = [v for v in values if _function_key(v) not in FUNCTION_NAMES]
    if unknown:
        raise ValueError('Unrecognized D6 room function label(s); refusing to silently drop denominator units: ' + ', '.join(unknown))
    result=set()
    for v in values:
        key=_function_key(v)
        if key in {'ldk','livingdiningkitchen'}:result.update(['LivingRoom','DiningRoom','Kitchen'])
        elif key=='livingdining':result.update(['LivingRoom','DiningRoom'])
        else:result.add(FUNCTION_NAMES[key])
    return sorted(result)


DEFAULT_CONSTRUCTION = dict(room_height_m=2.8, window_sill_m=.9, window_head_m=2.4,
    door_height_m=2.1, glass_visible_transmittance=.6, balcony_mode='enclosed_reference',
    door_glazing_policy='balcony_glass_other_opaque/1.0')


def _reference_door(source, balcony_ids):
    """Apply uniform reference door glazing while preserving source attributes without presenting defaults as generated material."""
    if source['kind']!='door':return source
    value=deepcopy(source)
    value.update(glazed=bool(balcony_ids),source_glazed=source.get('glazed'),
                 glazing_basis='balcony_glass_other_opaque_reference',
                 glazing_balcony_unit_ids=sorted(balcony_ids))
    return value


def _parts(geom, kind='polygon'):
    if geom is None or geom.is_empty:
        return []
    if kind == 'polygon' and geom.geom_type == 'Polygon':
        return [geom]
    if kind == 'line' and geom.geom_type in {'LineString', 'LinearRing'}:
        return [LineString(geom)]
    return [p for g in getattr(geom, 'geoms', []) for p in _parts(g, kind)]


def _segments(geom):
    return [LineString([a, b]) for line in _parts(geom, 'line')
            for a, b in zip(list(line.coords)[:-1], list(line.coords)[1:]) if hypot(b[0]-a[0], b[1]-a[1]) > EPS]


def _collinear_interval(line, host):
    """Return the actual collinear overlap interval on host; never projects offset windows onto a wall."""
    a, b = list(host.coords)[0], list(host.coords)[-1]
    n = host.length
    ux, uy = (b[0]-a[0])/n, (b[1]-a[1])/n
    values = []
    for x, y in [list(line.coords)[0], list(line.coords)[-1]]:
        if abs((x-a[0])*uy-(y-a[1])*ux) > EPS:
            return None
        values.append((x-a[0])*ux+(y-a[1])*uy)
    lo, hi = max(0., min(values)), min(n, max(values))
    return (lo, hi) if hi-lo > EPS else None


def _subsegment(line, interval):
    return [list(line.interpolate(interval[0]).coords[0]), list(line.interpolate(interval[1]).coords[0])]


def _issue(code, message, status='reference', blocking=(), units=(), openings=()):
    return dict(code=code, status=status, blocking_for=list(blocking), unit_ids=list(units),
                opening_ids=list(openings), message=message)


def _normal(segment, polygon):
    a, b = segment
    n = hypot(b[0]-a[0], b[1]-a[1])
    nx, ny = (b[1]-a[1])/n, -(b[0]-a[0])/n
    mid = [(a[0]+b[0])/2, (a[1]+b[1])/2]
    if polygon.contains(Point(mid[0]+nx*EPS*20, mid[1]+ny*EPS*20)):
        nx, ny = -nx, -ny
    return [nx, ny]


def _noded_walls(zone_polys, shell_polys, overrides=(), original_invalid_boundaries=()):
    boundaries = [p.boundary for p in shell_polys]+list(original_invalid_boundaries)
    if not boundaries:
        return []
    shell_edges = [edge for boundary in boundaries for edge in _segments(boundary)]
    noded = _segments(unary_union(boundaries+[p.boundary for p in zone_polys.values()]))
    # Net floor boundaries split unobstructed host segments; obstacle cut faces use their actual solid height
    # rather than extruding low obstacles into full-height opaque walls.
    lines = [line for line in noded if any(_collinear_interval(line, edge) is not None and
             _collinear_interval(line, edge)[1]-_collinear_interval(line, edge)[0] >= line.length-EPS for edge in shell_edges)]
    split_lines = []
    for line in lines:
        points = {0., line.length}
        for override, _ in overrides:
            for segment in _segments(override):
                interval = _collinear_interval(segment, line)
                if interval:
                    points.update(interval)
        ordered = sorted(points)
        split_lines.extend(LineString(_subsegment(line, (lo, hi))) for lo, hi in zip(ordered[:-1], ordered[1:]) if hi-lo > EPS)
    lines = split_lines
    # Deduplicate identical edges only within numerical precision; never bridge across wall thickness.
    seen, walls = set(), []
    for line in lines:
        ends = [list(line.coords)[0], list(line.coords)[-1]]
        key = tuple(sorted(tuple(round(x, 9) for x in p) for p in ends))
        if key in seen:
            continue
        seen.add(key)
        owners = [zid for zid, poly in zone_polys.items()
                  if any(_collinear_interval(line, edge) is not None and
                         _collinear_interval(line, edge)[1]-_collinear_interval(line, edge)[0] >= line.length-EPS
                         for edge in _segments(poly.boundary))]
        walls.append(dict(id='wall_'+str(len(walls)+1).zfill(4), segment=[list(p) for p in ends],
                          zone_ids=sorted(owners), thickness_m=0., thickness_basis='reference_zero_thickness_boundary'))
    return walls


def _invalid_occupancy(raw, spatial):
    """Reuse frozen shared occupancy evidence without turning it into valid room geometry or air zones."""
    originals = [shape(value) for value in raw.get('raw_geometry', []) if value is not None]
    originals = [poly for poly in originals if not poly.is_empty]
    if not originals:
        return None, None, []
    evidence = deepcopy(spatial.get('occupancy_evidence'))
    if evidence is not None and evidence.get('rule') == OCCUPANCY_RULE and evidence.get('geometry'):
        occupancy = shape(evidence['geometry'])
    else:
        occupancy, evidence = occupancy_from_raw(raw['raw_geometry'])
    if not occupancy.is_valid:
        raise ValueError('Shared non-empty invalid occupancy evidence geometry is invalid')
    boundaries = [part.boundary for original in originals for part in _parts(original)]
    return occupancy, evidence, boundaries


def _union_matching_portals(a, b):
    """Take the union of duplicate records on the same physical interface without bridging disjoint windows or picking between conflicting properties."""
    from shapely import line_merge
    fields=['kind','role','operability','opening_fraction','sill_m','head_m','visible_transmittance',
            'glazed','ignored_for','ignored_by_scenario','boundary_kind','external_via_open_balcony']
    if any(a.get(k)!=b.get(k) for k in fields) or {a['zone_a'],a['zone_b']}!={b['zone_a'],b['zone_b']}:
        return None
    def united_line(first, second):
        x,y=LineString(first),LineString(second)
        if _collinear_interval(x,y) is None or x.intersection(y).length<=EPS:return None
        merged=line_merge(unary_union([x,y]))
        # Shared contract expects a 2D endpoint pair; collinear interior split vertices are not extra bends or openings.
        return [list(merged.coords[0]),list(merged.coords[-1])] if merged.geom_type=='LineString' else None
    axis=united_line(a['segment'],b['segment'])
    if axis is None:return None
    aa,bb=a['aperture'],b['aperture'];fa={f['room_id']:f['segment'] for f in aa['faces']};fb={f['room_id']:f['segment'] for f in bb['faces']}
    if len(fa)!=len(aa['faces']) or len(fb)!=len(bb['faces']) or set(fa)!=set(fb):return None
    faces=[]
    for uid in sorted(fa):
        segment=united_line(fa[uid],fb[uid])
        if segment is None:return None
        faces.append(dict(room_id=uid,segment=segment))
    ea,eb=aa.get('external_face'),bb.get('external_face')
    if bool(ea)!=bool(eb):return None
    outside=united_line(ea,eb) if ea else None
    if ea and outside is None:return None
    cut=unary_union([shape(aa['cut_geometry']),shape(bb['cut_geometry'])])
    if cut.geom_type!='Polygon' or not cut.is_valid:return None
    result=deepcopy(a);ids=sorted(set(a['source_ids'])|set(b['source_ids']))
    result.update(id='physical_opening_'+digest([ids,axis])[:16],source_ids=ids,segment=axis,
                  length_m=LineString(axis).length,host_segments=[f['segment'] for f in faces]+([outside] if outside else []),
                  source_openings=deepcopy(a.get('source_openings',[a.get('source_opening')])+b.get('source_openings',[b.get('source_opening')])),
                  physical_union=dict(basis='same_plane_hosts_material_height_and_continuous_observed_geometry',
                                      source_ids=ids,geometry_added_outside_source_union=False))
    result['aperture']=dict(schema='wall_aperture/1.0',cut_geometry=mapping(cut),faces=faces,
                            external_face=outside,basis='union_of_matching_observed_physical_apertures')
    for key in ['source_opening','nominal_length_m','contact_component_id']:result.pop(key,None)
    return result


def _normalize_portals(rows):
    result=deepcopy(rows)
    changed=True
    while changed:
        changed=False
        for i,a in enumerate(result):
            for j in range(i+1,len(result)):
                b=result[j]
                if shape(a['aperture']['cut_geometry']).intersection(shape(b['aperture']['cut_geometry'])).area<=1e-8:continue
                merged=_union_matching_portals(a,b)
                if merged is not None:
                    result[i]=merged;result.pop(j);changed=True;break
            if changed:break
    return result


def _exclude_closed_entry_window_overlap(a,b):
    """Exclude only the window sub-span overlapped by a closed opaque entry door on the same interface without modifying source geometry."""
    window,door=(a,b) if a.get('kind')=='window' else (b,a)
    if (window.get('kind')!='window' or door.get('kind')!='door' or door.get('role')!='entry'
        or door.get('glazed') is not False or door.get('opening_fraction')!=0.
        or not door.get('ignored_by_scenario')
        or {window.get('zone_a'),window.get('zone_b')}!={door.get('zone_a'),door.get('zone_b')}
        or 'OUTSIDE' not in {door.get('zone_a'),door.get('zone_b')}):return None
    # Caller has already verified cut and vertical overlap; compute the shared planar interval along the window axis.
    span=_collinear_interval(LineString(door['segment']),LineString(window['segment']))
    if span is None:return None
    record=dict(rule='closed_opaque_entry_window_overlap_exclusion/1.0',
        reason='closed_opaque_entry_overlaps_window',blocking_opening_id=door['id'],
        interval_m=list(span),metrics=['O1','O2'],original_geometry_preserved=True,
        basis='exclude_planar_overlap_supply_only')
    window.setdefault('supply_exclusions',[]).append(record)
    return record


def _physical_reference_axis(component):
    """Define the aperture axis from the two verified clear faces for area accounting, independent of symbolic line offset."""
    segments=[f['segment'] for f in component['faces']]
    if component.get('external_face'):segments.append(component['external_face'])
    unique=[]
    for points in segments:
        line=LineString(points)
        if not any(line.hausdorff_distance(LineString(other))<=1e-7 for other in unique):unique.append(points)
    if len(unique)!=2:return deepcopy(component['axis_segment'])
    first,second=unique
    a,b=first;c,d=second
    if (b[0]-a[0])*(d[0]-c[0])+(b[1]-a[1])*(d[1]-c[1])<0:c,d=d,c
    result=[[(a[0]+c[0])/2,(a[1]+c[1])/2],[(b[0]+d[0])/2,(b[1]+d[1])/2]]
    if abs(LineString(result).length-component['clear_width_m'])>1e-6 or not component['cut'].buffer(1e-7).covers(LineString(result)):
        return deepcopy(component['axis_segment'])
    return result


def _disjoint_physical_faces(a,b):
    """Intersecting corner voids do not imply duplicated opening area; verify disjointness face-by-face."""
    def faces(row):
        aperture=row['aperture']
        segments=[f['segment'] for f in aperture['faces']]
        if aperture.get('external_face'):segments.append(aperture['external_face'])
        return [LineString(segment) for segment in segments]
    first,second=faces(a),faces(b)
    if not first or not second:return False
    for x in first:
        for y in second:
            span=_collinear_interval(x,y)
            if span is not None and span[1]-span[0]>EPS:return False
    return True


def _same_area_supply_interface(a, b):
    """Identify duplicate area-supply records resolvable by the current area proxy without treating material conflicts as repaired construction.

    Open passages and glazed openings may have different vertical bounds; the area module
    already deduplicates patches in (t, z). Applies only when both share identical physical
    hosts, transmit light, and have identical openable fractions. Opaque doors, closed entries,
    different hosts, or differing openable fractions are excluded.
    """
    from .apertures import optical, ventilating
    if not all(optical(row) and ventilating(row) for row in (a,b)):
        return False
    if {a['zone_a'],a['zone_b']}!={b['zone_a'],b['zone_b']}:
        return False
    if abs(a['opening_fraction']-b['opening_fraction'])>1e-9:
        return False
    first,second=LineString(a['segment']),LineString(b['segment'])
    span=_collinear_interval(first,second)
    if span is None or span[1]-span[0]<=EPS:
        return False
    def faces(row):
        ap=row['aperture'];result={f['room_id']:LineString(f['segment']) for f in ap['faces']}
        if len(result)!=len(ap['faces']):return {}
        if ap.get('external_face'):result['OUTSIDE']=LineString(ap['external_face'])
        return result
    fa,fb=faces(a),faces(b)
    if len(fa)!=2 or set(fa)!=set(fb):return False
    return all((interval:=_collinear_interval(fa[key],fb[key])) is not None
               and interval[1]-interval[0]>EPS for key in fa)


def build_model(packet, config):
    validate(packet)
    context = unit_lineage.circulation_context(packet['environment_context'],unit_lineage.build(packet['units']))
    construction = {**DEFAULT_CONSTRUCTION, **config.get('construction', {})}
    env = {'boundary_mode': 'independent_exposed_unit', **config.get('environment', {})}
    env_mode = {'declared': 'provided'}.get(env['boundary_mode'], env['boundary_mode'])
    context_mode = {'declared': 'provided'}.get(context['boundary_mode'], context['boundary_mode'])
    height = float(construction['room_height_m'])
    if height <= 0 or construction['window_head_m'] <= construction['window_sill_m'] or construction['window_head_m'] > height:
        raise ValueError('Invalid reference vertical heights')
    if not 0 <= construction['glass_visible_transmittance'] <= 1:
        raise ValueError('Invalid reference glass transmittance')
    integrity=packet['dwelling_integrity']
    units, zones, zone_polys, shell_polys, issues = [], [], {}, [], []
    open_balcony_polys, unroofed_polys = [], []
    invalid_geometry_evidence, invalid_boundaries = [], {}
    obstacle_rows = deepcopy(context.get('fixed_obstacles', [])) + deepcopy(context.get('walls', []))
    opaque = []
    for row in obstacle_rows:
        poly = shape(row['geometry'])
        if poly.is_valid and not poly.is_empty:
            opaque.append(dict(id=row['id'], geometry=mapping(poly), source_kind='wall' if row in context.get('walls',[]) else 'fixed_obstacle',z_min_m=row.get('z_min_m', 0.),
                               z_max_m=row.get('z_max_m', height), height_basis=row.get('height_basis', 'common_full_height_reference')))
    # Elevated overhangs (e.g., soffits) retain occlusion without removing potentially shaded floor area underneath.
    obstacle_union = unary_union([shape(o['geometry']) for o in opaque if o['z_min_m'] <= 0 < o['z_max_m']])
    for raw in packet['units']:
        uid = raw['id']; spatial = packet['spatial_validity']['units'][uid]
        status = 'invalid' if raw.get('invalid_reason') or spatial['status'] in {'invalid', 'conflict'} else 'unknown' if spatial['status'] == 'unknown' else 'valid'
        functions = _functions(raw['functions'])
        unit = dict(id=uid, functions=functions, source_functions=raw['functions'], source_room_ids=raw['source_room_ids'],
                    status=status, invalid_reason=raw.get('invalid_reason') or ('inter_room_conflict' if spatial['status'] == 'conflict' else None),
                    layout_eligible=uid not in integrity['excluded_unit_ids'] and not integrity['whole_dwelling_failed'],
                    applicable=True, score_daylight=bool(set(functions)&WINDOW_RATIO_SCOPE), score_ventilation=bool(set(functions)&VENT),
                    zone_ids=[], geometry=deepcopy(raw.get('geometry')), attributes=deepcopy(raw.get('attributes', {})))
        is_balcony = set(functions) == {'Balcony'}
        if is_balcony:
            unit['score_daylight'] = unit['score_ventilation'] = False
            openness = unit['attributes'].get('balcony_openness')
            unit['balcony_mode'] = openness or construction['balcony_mode']
            if openness is None:
                issues.append(_issue('balcony_enclosed_reference', 'Balcony with unspecified openness is modeled as a roofed enclosed reference zone.', units=[uid]))
        poly = numerical_components.physical_geometry(raw) if raw.get('geometry') else None
        if raw.get('numerical_component_evidence'):
            unit['numerical_component_evidence']=deepcopy(raw['numerical_component_evidence'])
            unit['physical_geometry']=mapping(poly)
        if poly is not None and poly.is_valid and not poly.is_empty:
            shell_polys.extend(_parts(poly))
            if is_balcony and unit.get('balcony_mode') == 'open':
                open_balcony_polys.append(poly)
                if unit['attributes'].get('roofed') is False:
                    unroofed_polys.append(poly)
        if status == 'invalid':
            occupied, occupancy_evidence, raw_boundaries = _invalid_occupancy(raw, spatial)
            if occupied is not None:
                # Keep original quality geometry invalid/None; occupancy only constrains envelope and occlusion without
                # fabricating valid rooms or removing failed instances. Even zero even-odd area preserves raw boundaries.
                if poly is None or not poly.is_valid:
                    shell_polys.extend(_parts(occupied))
                invalid_boundaries[uid] = [edge for boundary in raw_boundaries for edge in _segments(boundary)]
                unit['invalid_occupancy_geometry'] = mapping(occupied)
                unit['raw_geometry'] = deepcopy(raw.get('raw_geometry', []))
                evidence = dict(unit_id=uid, invalid_reason=unit['invalid_reason'],
                                occupancy_geometry=mapping(occupied), occupancy_evidence=occupancy_evidence,
                                original_boundary_geometry=mapping(unary_union(raw_boundaries)),
                                quality_geometry_repaired=False, creates_air_zone=False)
                invalid_geometry_evidence.append(evidence)
                issues.append(_issue('invalid_nonempty_geometry_physics_unresolved',
                    'Raw boundaries and shared occupancy of a non-empty invalid unit still constrain the envelope and occlusion, but its physical interior cannot be resolved; it cannot be dropped to grant exterior exposure to neighbors.',
                    'unknown', ['O1'], [uid]))
        if status == 'valid' and poly is not None:
            floor = poly.difference(obstacle_union) if not obstacle_union.is_empty else poly
            parts = sorted(_parts(floor), key=lambda p: (p.bounds, p.area))
            if context.get('structural_wall_lines'):
                # Full-height structural wall lines may split one semantic room into separate spatial components; never connect across walls by shared ID.
                linework=unary_union([floor.boundary]+[shape(w['geometry']).intersection(floor) for w in context['structural_wall_lines']])
                split=[p for p in polygonize(linework) if floor.covers(p.representative_point())]
                if abs(sum(p.area for p in split)-floor.area)>max(1.,floor.area)*1e-8:
                    raise ValueError('Structural wall-line splitting did not preserve net analysis floor area')
                parts=sorted(split,key=lambda p:(p.bounds,p.area))
            if not parts or sum(p.area for p in parts) <= EPS*EPS:
                unit.update(status='invalid', invalid_reason='no_net_floor_after_fixed_obstacles')
            for index, part in enumerate(parts):
                zid = uid+'__z'+str(index+1)
                unit['zone_ids'].append(zid)
                zone_polys[zid] = part
                zones.append(dict(id=zid, unit_id=uid, geometry=mapping(part), area_m2=part.area,
                                  height_m=height, volume_m3=part.area*height, status='valid',
                                  functions=functions, balcony_mode=unit.get('balcony_mode')))
        if status == 'unknown':
            issues.append(_issue('unknown_spatial_validity', 'Room spatial validity is unresolved.', 'unknown', ['O1', 'O2'], [uid]))
        units.append(unit)
    full_projection = unary_union(shell_polys)
    envelope = full_projection.difference(unary_union(open_balcony_polys)) if open_balcony_polys else full_projection
    # The roof encloses only the outer shell interior; interior voids are never turned into floor or air zones.
    roof = unary_union([Polygon(p.exterior) for p in _parts(full_projection)])
    if unroofed_polys:
        roof = roof.difference(unary_union(unroofed_polys))
    for row in context.get('open_courtyards', []):
        roof = roof.difference(shape(row['geometry']))
    exposure=shape(integrity['reference_enclosure'])
    # Unassigned space enclosed by the native wall network acts as roof occlusion only, never as a room or sky source.
    roof=unary_union([roof,exposure])
    if unroofed_polys:roof=roof.difference(unary_union(unroofed_polys))
    for row in context.get('open_courtyards',[]):roof=roof.difference(shape(row['geometry']))
    exterior=exposure.boundary
    overrides = [(shape(r['geometry']), r) for r in context.get('boundary_overrides', [])]
    source_wall_lines=deepcopy(context.get('structural_wall_lines',[]))
    extra_walls=[shape(row['geometry']) for row in source_wall_lines]
    walls = _noded_walls(zone_polys, shell_polys, overrides,
                         [edge for edges in invalid_boundaries.values() for edge in edges]+extra_walls)
    # Declared open balconies require explicit exterior semantics; unspecified balconies default to enclosed independent air zones.
    open_zones = {z['id'] for z in zones if z.get('balcony_mode') == 'open'}
    walls = [w for w in walls if not w['zone_ids'] or not set(w['zone_ids']) <= open_zones]
    candidates, invalid_openings, portal_rows = [], [], []
    balcony_sources={sid:u['id'] for u in units if u['functions']==['Balcony']
                     for sid in [u['id'],*u['source_room_ids']]}
    failed_host_ids={u['id'] for u in units if u['status']=='invalid' or not u.get('layout_eligible',True)}
    for original in context['openings']:
        selected,host_selection=eligible_aperture(original,failed_host_ids) if context['geometry_completeness']=='complete' else (original,None)
        active=selected if selected is not None else original
        source = _reference_door(deepcopy(active),{balcony_sources[r] for r in active.get('room_ids',[]) if r in balcony_sources}); oid = source['id']
        closed_opaque_entry = source['role'] == 'entry' and source['kind'] == 'door' and source.get('glazed') is not True
        ignored_for = ['O1', 'O2'] if closed_opaque_entry else ['O2'] if (
            source['role'] == 'entry' and source['kind'] == 'door' or
            source['kind'] == 'window' and source.get('operability') == 'fixed') else []
        if source['kind']=='door' and source.get('glazed') is not True and 'O1' not in ignored_for:ignored_for.append('O1')
        vertical=dimensions(source,construction)
        unknown_blocks = [metric for metric in ['O1', 'O2'] if metric not in ignored_for]
        base = dict(id=oid, source_ids=[oid], kind=source['kind'], role=source['role'], source_role=source['role'], host_role=None, status='invalid',
                    segment=source.get('segment'), zone_a=None, zone_b=None, host_wall_ids=[], host_segments=[],
                    length_m=0., basis=source['basis'], ignored_by_scenario=closed_opaque_entry, ignored_for=ignored_for,
                    glazed=source.get('glazed',source['kind']=='window'),
                    declared_room_ids=source.get('room_ids',[]),operability=source.get('operability','reference'),
                    opening_fraction=source.get('opening_fraction'))
        base.update(vertical)
        if host_selection:base['host_selection']=host_selection
        if selected is None:
            base.update(status='invalid',invalid_reason='opening_to_confirmed_failed_space',invalid_host_unit_ids=host_selection['failed_host_ids'])
            invalid_openings.append(base)
            issues.append(_issue('opening_to_confirmed_failed_space','Opening segment adjoining a confirmed failed host provides no supply; original space and opening are preserved.',
                'invalid',[],host_selection['failed_host_ids'],[oid]))
            continue
        if source['kind']=='door':
            base.update(source_glazed=original.get('glazed'),glazing_basis=source['glazing_basis'],
                        glazing_balcony_unit_ids=source['glazing_balcony_unit_ids'])
        unusable=unusable_opening_evidence(original,geometry_completeness=context.get('geometry_completeness'))
        if unusable is not None:
            base.update(status='invalid',invalid_reason='confirmed_unusable_generated_opening',
                        geometry_validity=unusable,source_opening=deepcopy(original))
            invalid_openings.append(base)
            issues.append(_issue('confirmed_unusable_generated_opening',
                'Complete output geometry confirms this opening is unusable; original record is preserved without cutting walls or fabricating hosts.',
                'invalid',units=source.get('room_ids',[]),openings=[oid]))
            continue
        if source.get('segment') is None:
            base.update(status='unknown', invalid_reason='unknown_planar_geometry')
            invalid_openings.append(base)
            issues.append(_issue('unknown_opening_geometry', 'Opening planar length or position is unresolved; daylight and ventilation blocking are determined separately by glazing and operability.', 'unknown', unknown_blocks, openings=[oid]))
            continue
        line = LineString(source['segment'])
        if line.length <= EPS or source.get('width_status')=='known' and source.get('effective_width', 0.) <= EPS:
            base['invalid_reason'] = 'zero_opening_length'; invalid_openings.append(base); continue
        # When only total segment length is known without a located clear span, never center a shorter clear width automatically.
        if source.get('width_status')=='unknown' or abs(source['effective_width']-line.length) > EPS:
            base['optical_extent_unknown']=True
            issues.append(_issue('unknown_effective_extent', 'Effective optical length is unresolved; topology may still inspect host spaces on either side of the given segment.', 'unknown', unknown_blocks, openings=[oid]))
        invalid_hosts = [uid for uid, edges in invalid_boundaries.items()
                         if uid in source.get('room_ids', [])
                         or (not source.get('aperture') and any(_collinear_interval(line, edge) is not None for edge in edges))]
        if invalid_hosts:
            confirmed=context.get('geometry_completeness')=='complete'
            base.update(status='invalid' if confirmed else 'unknown',
                        invalid_reason='opening_to_confirmed_failed_space' if confirmed else 'invalid_nonempty_host_geometry',
                        invalid_host_unit_ids=invalid_hosts)
            invalid_openings.append(base)
            issues.append(_issue('opening_to_confirmed_failed_space' if confirmed else 'invalid_nonempty_opening_interface',
                'Failed host space linked to this opening provides no daylight or ventilation supply; original boundaries and occupancy are retained rather than reclassifying the space as exterior.' if confirmed else
                'Opening touches the original interface of a non-empty invalid unit; the opposite side cannot become exterior merely because the invalid room lacks an air zone.',
                'invalid' if confirmed else 'unknown', [] if confirmed or 'O1' in ignored_for else ['O1'], invalid_hosts, [oid]))
            continue
        if source.get('aperture'):
            if any(s['kind']=='unassigned' for s in source['aperture'].get('physical_faces',[])):
                base.update(status='invalid',invalid_reason='opening_to_unassigned_interior_space_not_outside')
                invalid_openings.append(base);continue
            valid_rooms={u['id']:shape(u.get('physical_geometry',u['geometry'])) for u in units if u['status']=='valid' and u.get('geometry')}
            if not set(source['room_ids'])<=set(valid_rooms):
                base.update(status='invalid',invalid_reason='invalid_aperture_host_room');invalid_openings.append(base);continue
            from .metric_scope import opaque_internal_door_exclusion
            exclusion=opaque_internal_door_exclusion(source,units,zones,context,exposure,config)
            if exclusion is not None:
                hosts=exclusion['actual_zone_hosts']
                base.update(status='unknown',invalid_reason='nonaligned_internal_door_geometry_unresolved',
                    zone_a=hosts[source['room_ids'][0]],zone_b=hosts[source['room_ids'][1]],host_role='interior',
                    length_m=None,nominal_length_m=line.length,
                    metric_scope_exclusion=exclusion,source_aperture=deepcopy(source['aperture']))
                invalid_openings.append(base)
                issues.append(_issue('internal_door_geometry_outside_O1_O2_resource_scope',
                    'Source cut contacts only two valid interior rooms; ordinary opaque doors do not transmit daylight and O2 does not borrow exterior windows via ordinary rooms. Physical connectivity remains unknown without cutting walls, fabricating area, or declaring zero airflow.',
                    'unknown',[],units=source['room_ids'],openings=[oid]))
                continue
            from .metric_scope import unhosted_closed_entry_exclusion
            entry_exclusion=unhosted_closed_entry_exclusion(source,context,config)
            if entry_exclusion is not None:
                base.update(status='unknown',invalid_reason='closed_entry_host_geometry_unresolved',
                    length_m=None,nominal_length_m=line.length,
                    metric_scope_exclusion=entry_exclusion,source_aperture=deepcopy(source['aperture']))
                invalid_openings.append(base)
                issues.append(_issue('closed_entry_geometry_outside_O1_O2_resource_scope',
                    'Source cut lies wholly within solid walls and is separated planarly or vertically from all other openings; the frozen closed opaque entry shares wall reflectance without affecting known daylight or ventilation supply.',
                    'unknown',[],openings=[oid]))
                continue
            portal=validate_aperture(source,valid_rooms,unary_union([shape(w['geometry']) for w in context.get('walls',[])]))
            components=portal.get('components') or [dict(portal,axis_segment=list(line.coords),clear_width_m=line.length)]
            actual_total_width=sum(c['clear_width_m'] for c in components)
            base.update(dimensions(source,construction,planar_width_m=actual_total_width))
            for component in components:
                faces=component['faces'];outside=component['external_face'];owners=[]
                for face in faces:
                    lineface=LineString(face['segment'])
                    choices=[z['id'] for z in zones if z['unit_id']==face['room_id'] and
                        lineface.difference(zone_polys[z['id']].boundary.buffer(1e-7)).length<1e-7]
                    if len(choices)!=1:raise ValueError('Thick-wall aperture must correspond to a unique net zone component')
                    owners.append(choices[0])
                if len(owners) not in {1,2}:
                    raise ValueError('Multi-host opening in valid spaces requires explicit physical faces; multiple hosts cannot be treated as exterior')
                za=owners[0];zb=owners[1] if len(owners)==2 else 'OUTSIDE'
                balcony_ids=sorted({z['unit_id'] for z in zones if z['id'] in set(owners)&open_zones})
                via_open=bool(balcony_ids)
                if za in open_zones and zb in open_zones:continue
                if za in open_zones:za,zb=zb,'OUTSIDE'
                elif zb in open_zones:zb='OUTSIDE'
                if za=='OUTSIDE':continue
                inside_face=next(f for f in faces if f['room_id']==next(z['unit_id'] for z in zones if z['id']==za))
                resolved=_reference_door(original,{z['unit_id'] for z in zones if z['id'] in owners and z.get('balcony_mode')})
                glazed=resolved.get('glazed',source['kind']=='window')
                transmits=glazed or source['kind']=='open_passage'
                ignore=[k for k in ignored_for if k!='O1'] if transmits else sorted(set(ignored_for+['O1']))
                component_aperture=dict(schema='wall_aperture/1.0',cut_geometry=mapping(component['cut']),
                    faces=deepcopy(faces),external_face=deepcopy(outside),basis=source['aperture']['basis'])
                component_id=oid if len(components)==1 else oid+'__contact_'+digest(component['axis_segment'])[:12]
                row=dict(base,id=component_id,status='valid',zone_a=za,zone_b=zb,host_role='exterior' if zb=='OUTSIDE' else 'interior',
                    role='entry' if source['role']=='entry' else 'exterior' if zb=='OUTSIDE' else 'interior',
                    segment=_physical_reference_axis(component),source_reference_segment=deepcopy(component['axis_segment']),
                    reference_axis_basis='mean_of_two_verified_physical_faces_for_area_accounting',length_m=component['clear_width_m'],
                    host_segments=[f['segment'] for f in faces]+([outside] if outside else []),
                    host_wall_ids=[],aperture=component_aperture,source_opening=deepcopy(original),
                    nominal_length_m=line.length,contact_component_id=component.get('id'),
                    visible_transmittance=1. if source['kind']=='open_passage' else float(construction['glass_visible_transmittance']) if glazed else 0.,
                    glazed=glazed,ignored_for=ignore,ignored_by_scenario=source['role']=='entry' and not glazed,
                    boundary_kind='explicit_source_exterior' if zb=='OUTSIDE' else 'explicit_through_wall_interior',
                    outward_normal=_normal(inside_face['segment'],valid_rooms[inside_face['room_id']]) if zb=='OUTSIDE' else None,
                    external_via_open_balcony=via_open,open_balcony_unit_ids=balcony_ids,opening_shape='shared_O1_O2_through_wall_rectangle',construction_basis='frozen_common_reference')
                if source['kind']=='door':row.update(glazing_balcony_unit_ids=resolved['glazing_balcony_unit_ids'])
                portal_rows.append(row)
            continue
        matched, exact_boundary_match = False, False
        for wall in walls:
            host = LineString(wall['segment']); interval = _collinear_interval(line, host)
            if interval is None:
                continue
            exact_boundary_match = True
            owners = wall['zone_ids']
            if not owners or len(owners) > 2:
                continue
            segment = _subsegment(host, interval)
            part_line = LineString(segment)
            outdoor = context_mode == 'independent_exposed_unit' and len(owners) == 1 and any(_collinear_interval(part_line, e) is not None and
                _collinear_interval(part_line, e)[1]-_collinear_interval(part_line, e)[0] >= part_line.length-EPS for e in _segments(exterior))
            boundary_kind = 'reference_exterior' if outdoor else 'interior_or_sealed_hole'
            for boundary, override in overrides:
                if any(_collinear_interval(part_line, e) is not None for e in _segments(boundary)):
                    outdoor = override['kind'] in {'outdoor', 'courtyard'}
                    boundary_kind = override['kind']
            if len(owners) == 1 and not outdoor:
                continue
            za, zb = owners[0], owners[1] if len(owners) == 2 else 'OUTSIDE'
            open_balcony_ids=sorted({z['unit_id'] for z in zones if z['id'] in {za,zb}&open_zones})
            via_open_balcony=za in open_zones or zb in open_zones
            if za in open_zones or zb in open_zones:
                if za in open_zones and zb in open_zones:
                    continue
                if za in open_zones:
                    za, zb = zb, 'OUTSIDE'
                elif zb in open_zones:
                    zb = 'OUTSIDE'
            if za == 'OUTSIDE':
                continue
            is_window = source['kind'] == 'window'
            actual_balconies={z['unit_id'] for z in zones if z['id'] in owners and z.get('balcony_mode') is not None}
            resolved_source=_reference_door(original,actual_balconies)
            sill,head=vertical['sill_m'],vertical['head_m']
            operability = source.get('operability', 'reference')
            # Operability comes from actual output; the reference profile supplies defaults without overriding explicit fixed windows.
            fraction = vertical['opening_fraction']
            row = dict(**{**base, 'status': 'valid', 'segment': segment, 'zone_a': za, 'zone_b': zb,
                          'role': 'entry' if source['role'] == 'entry' else 'exterior' if zb == 'OUTSIDE' else 'interior',
                          'host_role': 'exterior' if zb == 'OUTSIDE' else 'interior',
                          'external_via_open_balcony':via_open_balcony,'open_balcony_unit_ids':open_balcony_ids,
                          'length_m': part_line.length, 'host_wall_ids': [wall['id']], 'host_segments': [segment],
                          'operability':operability,'opening_fraction':fraction},
                       outward_normal=_normal(segment, zone_polys[za]) if zb == 'OUTSIDE' else None,
                       visible_transmittance=1. if source['kind']=='open_passage' else float(construction['glass_visible_transmittance']) if source.get('glazed',is_window) else 0.,
                       boundary_kind=boundary_kind,
                       opening_shape='shared_O1_O2_vertical_rectangle',
                       construction_basis='frozen_common_reference', host_interval=list(interval))
            if source['kind']=='door':
                glazed=resolved_source['glazed']
                ignored=list(row['ignored_for'])
                if glazed:ignored=[item for item in ignored if item!='O1']
                elif 'O1' not in ignored:ignored.append('O1')
                row.update(glazed=glazed,visible_transmittance=float(construction['glass_visible_transmittance']) if glazed else 0.,
                           ignored_for=ignored,ignored_by_scenario=source['role']=='entry' and not glazed,
                           source_glazed=original.get('glazed'),glazing_basis=resolved_source['glazing_basis'],
                           glazing_balcony_unit_ids=resolved_source['glazing_balcony_unit_ids'])
            candidates.append(row); matched = True
        if not matched:
            base['invalid_reason'] = 'no_valid_host_or_external_connection'
            declared = source.get('room_ids', [])
            if declared and not exact_boundary_match and context.get('wall_thickness_status') == 'not_supplied':
                base.update(status='unknown', invalid_reason='declared_host_requires_unavailable_wall_interface')
                issues.append(_issue('unresolved_declared_host', 'Source opening declares host rooms that do not coincide with final boundaries; lacking wall-thickness interface data, it cannot be snapped or marked failed.',
                                     'unknown', unknown_blocks, units=declared, openings=[oid]))
            invalid_openings.append(base)
    # Take interval unions per actual wall segment; never bridge across disjoint hosts or solid pillars.
    normalized = []
    for wall in walls:
        rows = [o for o in candidates if wall['id'] in o['host_wall_ids']]
        if not rows:
            continue
        points = sorted({v for o in rows for v in o['host_interval']})
        pieces = []
        for lo, hi in zip(points[:-1], points[1:]):
            if hi-lo <= EPS:
                continue
            mid = (lo+hi)/2
            active = [o for o in rows if o['host_interval'][0]-EPS < mid < o['host_interval'][1]+EPS]
            if not active:
                continue
            row = deepcopy(active[0]); row['source_ids'] = sorted({s for o in active for s in o['source_ids']})
            properties = {(o['kind'], o['role'], o['operability'], o['opening_fraction'], o['sill_m'], o['head_m'], o['visible_transmittance']) for o in active}
            row['host_interval'] = [lo, hi]
            if len(properties) > 1:
                row.update(status='unknown', invalid_reason='overlapping_aperture_semantics_conflict')
                issues.append(_issue('overlapping_aperture_semantics_conflict', 'Overlapping openings on the same host have conflicting properties; area cannot be double-counted or arbitrarily chosen.', 'unknown', ['O1', 'O2'], openings=row['source_ids']))
            signature = (row['status'], tuple(sorted(properties,key=repr)), row['zone_a'], row['zone_b'])
            if pieces and pieces[-1][1] == signature and abs(pieces[-1][0]['host_interval'][1]-lo) < EPS:
                pieces[-1][0]['host_interval'][1] = hi
                pieces[-1][0]['source_ids'] = sorted(set(pieces[-1][0]['source_ids']) | set(row['source_ids']))
            else:
                pieces.append((row, signature))
        for row, _ in pieces:
            row['segment'] = _subsegment(LineString(wall['segment']), row.pop('host_interval'))
            row['host_segments'] = [row['segment']]
            row['length_m'] = LineString(row['segment']).length
            row['id'] = 'opening_'+digest([wall['id'], row['segment'], row['source_ids']])[:16]
            normalized.append(row)
    portal_rows=_normalize_portals(portal_rows)
    balcony_zone_ids={z['id'] for z in zones if next(u for u in units if u['id']==z['unit_id'])['functions']==['Balcony']}
    for i,a in enumerate(portal_rows):
        for b in portal_rows[i+1:]:
            if min(a['head_m'],b['head_m'])-max(a['sill_m'],b['sill_m'])<=EPS:continue
            if shape(a['aperture']['cut_geometry']).intersection(shape(b['aperture']['cut_geometry'])).area>1e-8:
                if _disjoint_physical_faces(a,b):
                    # Verified openings on distinct wall faces may share an interior corner void; O1/O2
                    # account for non-overlapping actual faces without double-counting shared void volume.
                    # Conflicts sharing the same wall face fall through to the blocking branch below.
                    for row,other in [(a,b),(b,a)]:
                        row.setdefault('shared_void_with_disjoint_faces',[]).append(other['id'])
                    continue
                excluded=_exclude_closed_entry_window_overlap(a,b)
                if excluded is not None:
                    issues.append(_issue('closed_entry_window_overlap_supply_excluded',
                        'Window span overlapped by a closed opaque entry door is excluded from O1/O2 supply; original axes, counts, and remaining window spans are preserved.',
                        'reference',[],openings=[a['id'],b['id']]))
                    continue
                if _same_area_supply_interface(a,b):
                    for row,other in [(a,b),(b,a)]:
                        row.setdefault('shared_area_supply_interface_with',[]).append(other['id'])
                    issues.append(_issue('overlapping_apertures_same_area_resource',
                        'Source open/glazed overlap is preserved; O1/O2 compute the deduplicated (t, z) area union for identical hosts and operability without double consumption.',
                        'reference',[],openings=[a['id'],b['id']]))
                    continue
                endpoints={a['zone_a'],a['zone_b'],b['zone_a'],b['zone_b']}
                if None not in endpoints and 'OUTSIDE' not in endpoints and not endpoints&balcony_zone_ids:
                    # The area proxy does not borrow exterior windows through ordinary interior rooms;
                    # retain internal conflict diagnostics without blocking independent exterior scoring.
                    for row in [a,b]:
                        row.update(status='unknown',invalid_reason='overlapping_internal_apertures_outside_supply_scope',
                            ignored_for=sorted(set(row.get('ignored_for',[]))|{'O1','O2'}),
                            metric_scope_exclusion=dict(basis='no_exterior_or_balcony_endpoint_in_frozen_area_proxy',geometry_repaired=False))
                    issues.append(_issue('overlapping_internal_apertures_outside_supply_scope',
                        'Overlapping internal openings are preserved as diagnostics; neither O1 nor O2 borrows exterior window supply through these interfaces.','unknown',[],openings=[a['id'],b['id']]))
                    continue
                for row in [a,b]:row.update(status='unknown',invalid_reason='overlapping_explicit_apertures')
                issues.append(_issue('overlapping_explicit_apertures','Matching duplicate cuts have been unified, but these openings still overlap in 3D with incompatible hosts, planes, or properties and cannot be arbitrarily resolved.','unknown',['O1','O2'],openings=[a['id'],b['id']]))
    normalized.extend(portal_rows)
    if env_mode != context_mode:
        issues.append(_issue('boundary_configuration_mismatch', 'Frozen input boundary_mode does not match runtime configuration.', 'unknown', ['O1', 'O2']))
    if context['geometry_completeness'] != 'complete':
        issues.append(_issue('incomplete_export_geometry', 'Opening export is incomplete; missing resolution cannot be treated as missing windows.', 'unknown', ['O1', 'O2']))
    if context['obstacles_status'] == 'unknown':
        issues.append(_issue('unknown_fixed_obstacles', 'Fixed obstacle layer status is unresolved.', 'unknown', ['O1', 'O2']))
    if context.get('walls') and context['openings']:
        blocked = set()
        excluded_sources={sid for row in invalid_openings if row['status']=='invalid' for sid in row['source_ids']}
        excluded_sources-={sid for row in normalized if row['status'] in {'valid','unknown'} for sid in row['source_ids']}
        for source in context['openings']:
            if source['id'] in excluded_sources:continue
            if unusable_opening_evidence(source,geometry_completeness=context.get('geometry_completeness')) is not None:continue
            if source.get('aperture'):continue
            # Explicit zero-wall open passages may coexist with thick walls elsewhere without fabricating a wall cut.
            if source['kind']=='open_passage' and any(source['id'] in o['source_ids'] and o['status']=='valid' for o in normalized):
                occupied=unary_union([shape(w['geometry']) for w in context.get('walls',[])])
                if LineString(source['segment']).intersection(occupied).length<=EPS:continue
            if source['role'] == 'entry' and source['kind'] == 'door':
                if source.get('glazed') is True:
                    blocked.add('O1')
            else:
                if source['kind'] in {'window', 'open_passage'} or source.get('glazed') is True:
                    blocked.add('O1')
                if source.get('operability') != 'fixed':
                    blocked.add('O2')
        if blocked:
            issues.append(_issue('thick_wall_aperture_reconstruction_missing',
                'Solid thick walls are provided without verified through-wall aperture cuts; walls are retained and affected metrics are blocked rather than letting openings penetrate uncut walls.',
                'unknown', sorted(blocked)))
    if packet['scale_quality'] == 'unknown':
        issues.append(_issue('unknown_scale', 'Metric scale source is unresolved; O1 is blocked.', 'unknown', ['O1']))
    if context_mode == 'independent_exposed_unit':
        issues.append(_issue('reference_exposure', 'Independent exposed reference unit; unknown surrounding site context is not claimed as recovered reality.'))
    issues.append(_issue('reference_zero_wall_thickness', 'Zero-thickness opaque boundaries are used when wall thickness is not supplied; rendered strokes are never treated as thick walls.'))
    if not units:
        issues.append(_issue('empty_generated_layout', 'Output confirms that no actual rooms were generated.', 'invalid'))
    # Open balconies determine actual exterior interfaces but do not enter indoor planar connectivity nodes.
    for unit in units:
        unit['zone_ids'] = [zid for zid in unit['zone_ids'] if zid not in open_zones]
    for wall in walls:
        wall['zone_ids'] = [zid for zid in wall['zone_ids'] if zid not in open_zones]
    result = dict(schema=VERSION, packet_id=packet['packet_id'], matching_id=packet['matching_id'],
        opening_category=packet['opening_category'], coordinates=packet['coordinates'], scale_quality=packet['scale_quality'],
        dwelling_integrity=deepcopy(integrity),
        units=units, zones=[z for z in zones if z['id'] not in open_zones], openings=normalized+invalid_openings, wall_segments=walls,
        opaque_obstacles=opaque, envelope=mapping(envelope), roof_geometry=mapping(roof),
        source_wall_lines=source_wall_lines,
        boundary_mode=env_mode, construction=construction, issues=issues,
        invalid_geometry_evidence=invalid_geometry_evidence,
        open_balcony_unit_ids=[u['id'] for u in units if u.get('balcony_mode') == 'open'],
        outside_node='OUTSIDE', empty_layout=not bool(units),
        geometry_precision=deepcopy(context.get('geometry_precision', {})), source_sha256=deepcopy(context.get('source_sha256', {})),
        limitations=['actual_planar_connected_components_no_airflow_model', 'no_room_geometry_repair', 'no_unsubmitted_apertures',
                     'sealed_roof_over_unknown_inner_holes', 'image_coordinates_x_right_y_down'])
    result['aperture_geometry_id']=digest([dict(id=o['id'],segment=o.get('segment'),sill_m=o.get('sill_m'),head_m=o.get('head_m')) for o in result['openings']])
    from .exterior_supply import certify
    certificate=certify(result,context,config)
    if certificate is not None:result['no_exterior_supply_certificate']=certificate
    result['model_id'] = digest(result)
    return result
