"""Freeze all generated units and actual geometric adjacency for D4 (spatial organization); never re-matches or reads native model files."""
from copy import deepcopy
from itertools import combinations
from shapely.geometry import mapping
from shapely.ops import unary_union
from .frozen import digest, input_digests, validate_frozen
from .source_integrity import inspect as inspect_sources,validate_units as validate_source_units
from . import unit_lineage
from .geometry_rules import geometry, require, adjacent, validate_bounds
from .spatial_validity import check
from . import dwelling_integrity
from .opening_context import merge_visual_context

VERSION = 'd3_units/1.0'


def parts(poly):
    if poly.is_empty:
        return []
    return sorted(list(poly.geoms) if poly.geom_type == 'MultiPolygon' else [poly],
                  key=lambda p: (p.bounds, p.normalize().wkb_hex))


def prepare(req, gen, matching, context, area_ranges=None, validity_config=None):
    validate_frozen(matching, req, gen, area_ranges)
    require(context.get('schema') == 'd3_context/1.0', 'd3_context/1.0 schema is required')
    require(context.get('case_id') == gen['case_id'], 'D4 context case_id does not match generated layout')
    require(context.get('coordinates') == gen['coordinates'], 'D4 context coordinates do not match generated layout')
    require(gen['coordinates']['unit'] == 'm', 'D4 requires coordinate unit m')
    require(context.get('semantics_complete') is True, 'Incomplete functional semantics: adapter must declare semantics_complete=True')
    rooms = {r['id']: r for r in gen['rooms']}
    definitions = context.get('units')
    if definitions is None:
        definitions = [dict(id=uid, source_room_ids=[uid], functions=[r['type']],
                            applicable=True, role='room') for uid, r in rooms.items()]
    units, seen, ids = [], set(), set()
    for spec in definitions:
        uid = spec['id']; sources = spec['source_room_ids']
        require(isinstance(uid, str) and uid and uid not in ids, 'Unit ID is empty or duplicated')
        require(sources and len(set(sources)) == len(sources) and set(sources) <= set(rooms)
                and not seen.intersection(sources), 'Unit source_room_ids are missing, duplicated, or reference unknown rooms')
        require(type(spec.get('applicable')) is bool, 'Unit applicability must be declared as a boolean')
        if not spec['applicable']:
            require(spec.get('role') == 'excluded_accessory' and spec.get('exclusion_basis'), 'Excluded units require role=excluded_accessory and exclusion_basis')
        if len(sources) > 1:
            require(spec.get('merge_reason') == 'auxiliary_split' and spec.get('merge_basis'), 'Merging multiple source rooms is allowed only for confirmed auxiliary_split with merge_basis')
        functions = spec.get('functions')
        require(isinstance(functions, list) and functions and all(isinstance(x, str) and x for x in functions), 'Unit functions must be a non-empty list of non-empty strings')
        raw = [deepcopy(rooms[x]['geometry']) for x in sources]
        poly,source_report=inspect_sources(raw,sources,gen['coordinates'],validity_config)
        reason=source_report['invalid_reason'];invalid=bool(reason)
        attributes = deepcopy(spec.get('attributes', {}))
        require(isinstance(attributes, dict), 'attributes must be a dictionary')
        if attributes:
            require(spec.get('attributes_basis'), 'Unit attributes (such as service balcony or private ownership) require attributes_basis')
        units.append(dict(id=uid, source_room_ids=sources, functions=functions,
                          applicable=spec['applicable'], role=spec.get('role', 'room'), attributes=attributes,
                          attributes_basis=spec.get('attributes_basis'), geometry=None if invalid or poly.is_empty else mapping(poly),
                          raw_geometry=raw,source_integrity=source_report, invalid_reason=reason))
        seen.update(sources); ids.add(uid)
    require(seen == set(rooms), 'All generated rooms must be included, including unmatched and extra rooms')
    from .numerical_components import attach_unit,physical_geometry,physical_parts
    for unit in units:attach_unit(unit,gen)
    lineage=unit_lineage.build(units)
    source_to_unit=lineage['source_to_unit']
    unit_lineage.resolve_owners(units,lineage)
    scope=unit_lineage.spatial_context(context.get('spatial_context'),lineage)
    validity = check(units, gen['coordinates'], scope, validity_config)
    scope = scope or {}
    floors = {v.get('floor_id', scope.get('single_floor_id')) for v in scope.get('rooms', {}).values()}
    floors.add(scope.get('single_floor_id'))
    require(len(floors - {None}) <= 1, 'D4 supports single-floor 2D evaluation only')
    # Freeze each connected geometric component to prevent disconnected fragments of one room from creating spurious graph bridges.
    components, bounds = [], {}
    ac = gen.get('adjacency_context', {})
    require(ac.get('bounds_mode') in {'room_geometry', 'provided'} and ac.get('walls_status') in {'none', 'provided'},
            'Unified adjacency_context with valid bounds_mode and walls_status is required')
    walls = gen.get('walls', [])
    require(isinstance(walls, list) and (ac['walls_status'] != 'none' or not walls), 'Wall declaration conflicts with walls_status')
    require(ac['walls_status'] != 'provided' or 'walls' in gen, 'walls_status=provided requires a walls field')
    for w in walls:
        require(len(w.get('room_ids', [])) == 2 and set(w['room_ids']) <= set(rooms), 'Wall must reference two known rooms')
        require(w.get('thickness', 0) >= 0, 'Wall thickness cannot be negative')
        geometry(dict(type='LineString', coordinates=[w['start'], w['end']]), 'line')
    for u in units:
        poly = physical_geometry(u)
        for index, part in physical_parts(u):
            cid = u['id'] + ':' + str(index)
            components.append(dict(id=cid, unit_id=u['id'], geometry=mapping(part), area=part.area))
        if ac['bounds_mode'] == 'provided' and validity['units'][u['id']]['status'] == 'valid':
            source_bounds = []
            for sid in u['source_room_ids']:
                require('bounds_geometry' in rooms[sid], 'Missing bounds_geometry for source room')
                b = geometry(rooms[sid]['bounds_geometry']); p = geometry(rooms[sid]['geometry'])
                validate_bounds(p, b, [w for w in walls if sid in w['room_ids']])
                source_bounds.append(b)
            bounds[u['id']] = unary_union(source_bounds)
    eligible = [c for c in components if validity['units'][c['unit_id']]['status'] == 'valid']
    edge_rows = []
    shapes = {c['id']: geometry(c['geometry']) for c in components}
    for a, b in combinations(eligible, 2):
        if a['unit_id'] == b['unit_id']:
            continue
        pa, pb = shapes[a['id']], shapes[b['id']]
        pair_walls = [w for w in walls if {source_to_unit[s] for s in w['room_ids']} == {a['unit_id'], b['unit_id']}]
        if adjacent(pa, pb, bounds.get(a['unit_id'], pa), bounds.get(b['unit_id'], pb), pair_walls,
                    other_rooms=[p for cid, p in shapes.items() if cid not in {a['id'], b['id']}],
                    bounds_validated=True, overlap_area_tolerance=validity['config']['area_tolerance']):
            edge_rows.append(dict(components=[a['id'], b['id']], units=[a['unit_id'], b['unit_id']],
                                  basis='actual_geometry_shared_interface_d1_profile'))
    packet = dict(unit_lineage=lineage,schema=VERSION, case_id=gen['case_id'], matching_id=matching['matching_id'],
                  input_digests=input_digests(req, gen, area_ranges), context_sha256=digest(context),
                  coordinates=deepcopy(gen['coordinates']), units=units, components=components,
                  adjacency=edge_rows, adjacency_profile='shared_geometry_rules_min_interface_0.35m',
                  spatial_validity=validity, visual_context=merge_visual_context(gen,context.get('visual_context')),
                  axis=deepcopy(context.get('axis', dict(phi_rad=0., origin=[0., 0.], basis='input_axes'))),
                  scale_quality=context.get('scale_quality', 'unknown'))
    if 'opening_category' in gen:
        packet['opening_category'] = gen['opening_category']
        packet['opening_evidence'] = deepcopy(gen['opening_evidence'])
    packet['dwelling_integrity'] = dwelling_integrity.check(gen, units, validity, context)
    # Geometric adjacency and the dwelling gate use the same certified wall interfaces.
    # They never imply an actual doorway or accessible circulation edge.
    known = {frozenset(edge['components']) for edge in edge_rows}
    owners = {part['id']: part['unit_id'] for part in components}
    for edge in packet['dwelling_integrity']['edges']:
        if edge.get('supported_length_m', 0) < .35:
            continue
        a, b = edge['components']
        pair = frozenset((a, b))
        if pair not in known and owners[a] != owners[b]:
            edge_rows.append(dict(components=[a, b], units=[owners[a], owners[b]],
                                  basis=edge['basis'], supported_length_m=edge['supported_length_m']))
            known.add(pair)
    from .unresolved_openings import attach
    attach(packet, gen, context)
    packet['packet_id'] = digest(packet)
    return packet


def validate(packet):
    from .unresolved_openings import validate_packet
    validate_packet(packet)
    require(packet.get('schema') == VERSION and packet.get('matching_id'), 'Missing frozen D4 units packet or matching_id')
    validate_source_units(packet['units'],packet['coordinates'],packet['spatial_validity']['config'])
    if packet.get('unit_lineage'):unit_lineage.validate(packet['unit_lineage'],packet['units'])
    require(packet.get('packet_id') == digest({k: v for k, v in packet.items() if k != 'packet_id'}), 'Frozen D4 units packet has been modified')
    dwelling_integrity.validate(packet)
    report = packet['spatial_validity']
    require(report.get('report_id') == digest({k: v for k, v in report.items() if k != 'report_id'}), 'Spatial validity report digest mismatch')


def main():
    import argparse
    from pathlib import Path
    from .storage import read, write_once
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['requirements', 'generated', 'matching', 'context', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    p.add_argument('--area-ranges', type=Path)
    a = p.parse_args()
    write_once(a.output, prepare(read(a.requirements), read(a.generated), read(a.matching), read(a.context),
                                read(a.area_ranges) if a.area_ranges else None))


if __name__ == '__main__':
    main()
