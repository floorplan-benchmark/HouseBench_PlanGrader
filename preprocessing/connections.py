"""Direct room-to-room connections in the submitted geometry (no GT or route search)."""
from itertools import combinations, product
from math import isclose

from shapely import set_precision
from shapely.geometry import GeometryCollection

from .aperture_eligibility import select
from .aperture_interfaces import (
    offset_drawn_contacts,
    unconnected_drawn_door,
    unusable_opening_evidence,
    validate_aperture,
)
from .geometry_rules import finite, geometry, require
from .opening_context import merge_visual_context


def _component_pairs(component):
    sides = component.get('physical_faces')
    if sides:
        if len(sides) == 2 and all(side['kind'] == 'rooms' for side in sides):
            yield from product(sides[0]['room_ids'], sides[1]['room_ids'])
    elif len(component['faces']) == 2 and not component.get('external_face'):
        yield tuple(f['room_id'] for f in component['faces'])


def _line_pairs(opening, rooms, walls):
    # A drawn zero-thickness portal must lie on a positive-length common net boundary.
    axis = geometry(dict(type='LineString', coordinates=opening.get('segment')), 'line')
    width = opening.get('effective_width')
    require(
        opening.get('width_status') == 'known' and finite(width) and isclose(width, axis.length, abs_tol=1e-6),
        'Line opening is missing a consistent effective width',
        code='needs_data',
        metric='O5',
    )
    line = set_precision(axis, 1e-8)
    for u, v in combinations(opening.get('room_ids', []), 2):
        if u not in rooms or v not in rooms:
            continue
        common = set_precision(rooms[u], 1e-8).boundary.intersection(set_precision(rooms[v], 1e-8).boundary)
        if any(part.length > 4e-7 for part in _parallel_parts(common, line, walls)):
            yield u, v


def _parallel_parts(common, line, walls):
    from shapely.geometry import LineString
    p, q = line.coords[0], line.coords[-1]
    for a, b in _line_segments(common):
        edge = LineString([a, b])
        cross = (b[0] - a[0]) * (q[1] - p[1]) - (b[1] - a[1]) * (q[0] - p[0])
        if edge.length and abs(cross) <= 1e-7 * edge.length * line.length:
            yield edge.intersection(line.buffer(1e-7, cap_style='flat')).difference(walls)


def _line_segments(geom):
    if geom.geom_type in ('LineString', 'LinearRing'):
        coords = list(geom.coords)
        yield from zip(coords, coords[1:])
    else:
        for part in getattr(geom, 'geoms', ()):
            yield from _line_segments(part)


def observed_connections(gen, shapes, failed_ids, requested_pairs):
    """Keep opening IDs by pair and type. A claim about two hosts alone proves no passage."""
    openings = gen.get('openings')
    require(
        isinstance(openings, list) and 'opening_evidence' in gen,
        'Typed adjacency requirements require generated openings list and opening_evidence completeness',
        code='needs_data',
        metric='O5',
    )
    info = merge_visual_context(gen, None)['opening_information']
    evidence = gen['opening_evidence']
    require(
        all(isinstance(o, dict) and isinstance(o.get('id'), str) and o['id'] for o in openings)
        and len({o['id'] for o in openings}) == len(openings),
        'Missing or duplicate opening id',
        metric='O5',
    )
    for kind, field in [('door', 'door_count'), ('window', 'window_count'), ('open_passage', 'open_passage_count')]:
        if field in evidence:
            require(
                sum(o.get('kind') == kind for o in openings) == evidence[field],
                'Openings list does not match observed count for: ' + field,
                code='needs_data',
                metric='O5',
            )
    rooms = {uid: p for uid, p in shapes.items() if uid not in failed_ids and not p.is_empty and p.is_valid}
    wall_record = gen.get('wall_occupancy', {}).get('geometry')
    walls = geometry(wall_record, empty=True) if wall_record is not None else GeometryCollection()
    complete = info == 'complete' or (info == 'none' and evidence.get('source_status') == 'completed')
    completeness = 'complete' if complete else 'partial'
    found = {pair: {'door': [], 'open': []} for pair in requested_pairs}
    for opening in openings:
        if opening.get('role') != 'interior' or opening['kind'] not in {'door', 'open_passage'}:
            continue
        hosts = set(opening.get('room_ids', []))
        if not any(set(pair) <= hosts for pair in requested_pairs):
            continue
        if unusable_opening_evidence(opening, geometry_completeness=completeness):
            continue
        opening, _ = select(opening, failed_ids)
        if opening is None or unconnected_drawn_door(opening, rooms, completeness):
            continue
        if opening.get('aperture'):
            observed = offset_drawn_contacts(opening, rooms, walls) if complete else None
            if observed:
                pairs = [observed['record']['source_room_ids']]
            else:
                portal = validate_aperture(opening, rooms, walls)
                pairs = [pair for component in portal['components'] for pair in _component_pairs(component)]
        else:
            require(
                wall_record is not None or gen.get('adjacency_context', {}).get('walls_status') == 'none',
                'Line opening requires wall_occupancy or adjacency_context.walls_status == "none"',
                code='needs_data',
                metric='O5',
            )
            pairs = _line_pairs(opening, rooms, walls)
        mode = 'open' if opening['kind'] == 'open_passage' else 'door'
        for pair in {tuple(sorted(p)) for p in pairs} & requested_pairs:
            found[pair][mode].append(opening['id'])
    return found, completeness


def connection_score(mode, spatial, observations, completeness):
    door, opened = bool(observations['door']), bool(observations['open'])
    if mode == 'adjacent_without_door':
        if not spatial or door:
            return False
        require(
            completeness == 'complete',
            'Incomplete opening observations; cannot confirm absence of a door between the specified rooms',
            code='needs_data',
            metric='O5',
        )
        return True
    passed = {
        'door': door,
        'open': opened,
        'door_or_open': door or opened,
        'door_and_open': door and opened,
    }[mode]
    require(
        passed or completeness == 'complete',
        'Incomplete opening observations; cannot confirm absence of the required connection',
        code='needs_data',
        metric='O5',
    )
    return passed
