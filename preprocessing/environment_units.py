"""Freeze D6 (daylight & ventilation) units and openings; reuses requirement matching without reading ground truth or model files."""
from copy import deepcopy
from math import hypot

from shapely.geometry import mapping
from shapely.ops import unary_union

from .frozen import digest, input_digests, validate_frozen
from .source_integrity import inspect as inspect_sources,validate_units as validate_source_units
from . import unit_lineage
from .geometry_rules import geometry, require, finite
from .spatial_validity import check
from . import dwelling_integrity
from .aperture_interfaces import unusable_opening_evidence

VERSION = 'd6_units/1.0'
CONTEXT_VERSION = 'd6_context/1.0'


def validate_context(context, coordinates, room_ids):
    from .unresolved_openings import validate_observations, FIELD
    if FIELD in context or 'opening_resolution_status' in context:
        validate_observations(context.get(FIELD,[]), room_ids,
            known_opening_ids=[o.get('id') for o in context.get('openings', [])],
            entry=context.get('entry'), geometry_completeness=context.get('geometry_completeness'),
            opening_resolution_status=context.get('opening_resolution_status'))
    require(context.get('schema') == CONTEXT_VERSION, 'd6_context/1.0 schema is required')
    require(context.get('coordinates') == coordinates and coordinates.get('unit') == 'm', 'D6 coordinates must match and use unit m')
    require(context.get('semantics_complete') is True, 'Functional semantics must be declared complete')
    require(context.get('geometry_completeness') in {'complete', 'partial', 'unknown'}, 'Missing or invalid geometry_completeness')
    require(context.get('obstacles_status') in {'none', 'provided', 'unknown'}, 'Missing or invalid obstacles_status')
    require(context.get('basis'), 'Environment context requires a non-empty basis')
    require(context.get('boundary_mode') in {'independent_exposed_unit', 'provided', 'declared'}, 'Missing or invalid boundary_mode')
    ids = set()
    for field in ['walls', 'fixed_obstacles', 'boundary_overrides']:
        require(isinstance(context.get(field), list), field + ' must be an explicit list')
        for row in context[field]:
            require(row.get('id') and row['id'] not in ids, 'Missing or duplicate environment geometry ID')
            ids.add(row['id'])
            geometry(row.get('geometry'), 'line' if field == 'boundary_overrides' else 'area')
            if field == 'boundary_overrides':
                require(row.get('kind') in {'party_wall', 'core', 'sealed', 'outdoor', 'courtyard'}, 'Invalid boundary_override kind')
                require(row.get('basis'), 'Boundary override requires a non-empty basis')
    require(context['obstacles_status'] != 'none' or not context['fixed_obstacles'], 'Fixed obstacles conflict with obstacles_status=none')
    for row in context.get('structural_wall_lines',[]):
        require(row.get('id') and row['id'] not in ids and row.get('basis'),'Native structural wall line is missing id or basis')
        ids.add(row['id']);geometry(row.get('geometry'),'line')
    for row in context.get('open_courtyards', []):
        geometry(row.get('geometry'))
        require(row.get('basis'), 'Open courtyard requires an explicit basis; never treat unallocated voids as courtyards')
    require(isinstance(context.get('openings'), list), 'openings must be an explicit list')
    for row in context['openings']:
        require(row.get('id') and row['id'] not in ids, 'Missing or duplicate opening ID')
        ids.add(row['id'])
        require(row.get('kind') in {'door', 'window', 'open_passage'}, 'Invalid opening kind')
        require(row.get('role') in {'entry', 'interior', 'exterior'}, 'Invalid opening role')
        require(row.get('width_status') in {'known', 'unknown'}, 'Missing or invalid opening width_status')
        segment = row.get('segment')
        if segment is None:
            require(row['width_status'] == 'unknown', 'Opening with known width must provide 2D segment endpoints')
        else:
            require(isinstance(segment, (list, tuple)) and len(segment) == 2
                    and all(len(p) == 2 and all(finite(x) for x in p) for p in segment), 'Opening segment must be a pair of finite 2D endpoints')
            if row['width_status'] == 'known':
                require(finite(row.get('effective_width')) and 0 <= row['effective_width'] <= hypot(
                    segment[1][0]-segment[0][0], segment[1][1]-segment[0][1])+1e-8, 'Invalid effective planar opening width')
        require(row['width_status'] != 'unknown' or row.get('effective_width') is None, 'effective_width must be null when width_status is unknown')
        require(row.get('operability', 'reference') in {'fixed', 'operable', 'reference'}, 'Invalid opening operability attribute')
        if 'opening_fraction' in row:
            require(finite(row['opening_fraction']) and 0 <= row['opening_fraction'] <= 1, 'opening_fraction must be a finite number in [0, 1]')
        if 'sill_m' in row or 'head_m' in row:
            require(all(k in row for k in ['sill_m','head_m','vertical_basis']) and finite(row.get('sill_m')) and finite(row.get('head_m')) and 0<=row['sill_m']<row['head_m'],'sill_m, head_m, and vertical_basis must be provided together with 0 <= sill_m < head_m')
        if 'effective_openable_area_m2' in row:
            require(finite(row['effective_openable_area_m2']) and row['effective_openable_area_m2']>=0 and row.get('openable_area_basis'),'effective_openable_area_m2 must be finite non-negative and include openable_area_basis')
        if 'glazed' in row:
            require(type(row['glazed']) is bool, 'glazed must be a boolean')
        require(row.get('basis'), 'Opening requires a non-empty basis')
        require(set(row.get('room_ids', [])) <= set(room_ids), 'Opening references an unknown room')
        unusable_opening_evidence(row,geometry_completeness=context['geometry_completeness'])


def prepare(req, gen, matching, context, area_ranges=None, validity_config=None):
    validate_frozen(matching, req, gen, area_ranges)
    require(context.get('case_id') == gen['case_id'], 'D6 context case_id does not match generated layout')
    require(gen.get('opening_category') in {'none', 'doors', 'doors_windows'}, 'Generated payload is missing a valid opening_category')
    rooms = {r['id']: r for r in gen['rooms']}
    require(len(rooms) == len(gen['rooms']), 'Duplicate generated room ID')
    validate_context(context, gen['coordinates'], rooms)
    evidence = gen.get('opening_evidence', {})
    if 'supports_doors' in evidence or 'supports_windows' in evidence:
        sd, sw = evidence.get('supports_doors'), evidence.get('supports_windows')
        require(type(sd) is bool and type(sw) is bool and (not sw or sd), 'Invalid door/window capability declaration')
        require(gen['opening_category'] == ('doors_windows' if sw else 'doors' if sd else 'none'), 'opening_category conflicts with supports_doors/supports_windows flags')
    require(gen['opening_category'] != 'none' or not context['openings'], 'opening_category=none conflicts with provided openings')
    require(gen['opening_category'] != 'doors' or all(o['kind'] != 'window' for o in context['openings']), 'opening_category=doors cannot include window openings')
    specs = context.get('units')
    if specs is None:
        specs = [dict(id=uid, source_room_ids=[uid], functions=[r['type']]) for uid, r in rooms.items()]
    units, seen, ids = [], set(), set()
    for spec in specs:
        uid, sources = spec.get('id'), spec.get('source_room_ids')
        require(uid and uid not in ids and isinstance(sources, list) and sources
                and len(sources) == len(set(sources)) and set(sources) <= set(rooms)
                and not seen.intersection(sources), 'Invalid or duplicated evaluation unit ID or source_room_ids')
        if len(sources) > 1:
            require(spec.get('merge_reason') in {'actual_open_composite', 'auxiliary_split'} and spec.get('merge_basis'),
                    'Composite open units require a verified merge_reason and merge_basis; never merge due to overlap')
        functions = spec.get('functions')
        require(isinstance(functions, list) and functions and all(isinstance(f, str) and f for f in functions), 'Unit functions must be a non-empty list of non-empty strings')
        attributes = spec.get('attributes', {})
        require(isinstance(attributes, dict), 'Unit attributes must be a dictionary')
        require(not attributes or spec.get('attributes_basis'), 'Unit attributes (such as balcony properties) require attributes_basis')
        if 'balcony_openness' in attributes:
            require(attributes['balcony_openness'] in {'open', 'enclosed'}, 'Invalid balcony_openness attribute')
        if 'external_openable_area_m2' in attributes:
            require(finite(attributes['external_openable_area_m2']) and attributes['external_openable_area_m2']>=0,'external_openable_area_m2 must be finite and non-negative')
        if 'roofed' in attributes:
            require(type(attributes['roofed']) is bool, 'roofed must be a boolean')
        raw = [deepcopy(rooms[s]['geometry']) for s in sources]
        poly,source_report=inspect_sources(raw,sources,gen['coordinates'],validity_config)
        reason=source_report['invalid_reason'];invalid=bool(reason)
        units.append(dict(id=uid, source_room_ids=sources, functions=deepcopy(functions),
                          geometry=None if poly is None or poly.is_empty else mapping(poly), raw_geometry=raw,source_integrity=source_report,
                          invalid_reason=reason, applicable=True, role=spec.get('role', 'room'),
                          attributes=deepcopy(attributes), attributes_basis=spec.get('attributes_basis')))
        seen.update(sources); ids.add(uid)
    require(seen == set(rooms), 'All generated instances must be retained, including empty slots and unmatched instances')
    from .numerical_components import attach_unit
    for unit in units:attach_unit(unit,gen)
    lineage=unit_lineage.build(units)
    unit_lineage.resolve_owners(units,lineage)
    scope = unit_lineage.spatial_context(context.get('spatial_context'),lineage)
    if scope:
        floors = {r.get('floor_id', scope.get('single_floor_id')) for r in scope.get('rooms', {}).values()}
        floors.add(scope.get('single_floor_id'))
        require(len(floors - {None}) <= 1, 'D6 supports single-floor 2D evaluation only')
    validity = check(units, gen['coordinates'], scope, validity_config)
    packet = dict(unit_lineage=lineage,schema=VERSION, case_id=gen['case_id'], matching_id=matching['matching_id'],
                  input_digests=input_digests(req, gen, area_ranges), context_sha256=digest(context),
                  coordinates=deepcopy(gen['coordinates']), scale_quality=context.get('scale_quality', 'unknown'),
                  opening_category=gen['opening_category'], opening_evidence=deepcopy(evidence), units=units,
                  spatial_validity=validity, environment_context=deepcopy(context))
    packet['dwelling_integrity'] = dwelling_integrity.check(gen, units, validity, context)
    from .unresolved_openings import attach
    attach(packet, gen, context)
    packet['packet_id'] = digest(packet)
    return packet


def validate(packet):
    from .unresolved_openings import validate_packet
    validate_packet(packet)
    require(packet.get('schema') == VERSION and packet.get('matching_id'), 'Missing frozen D6 units packet or matching_id')
    validate_source_units(packet['units'],packet['coordinates'],packet['spatial_validity']['config'])
    if packet.get('unit_lineage'):unit_lineage.validate(packet['unit_lineage'],packet['units'])
    require(packet.get('packet_id') == digest({k: v for k, v in packet.items() if k != 'packet_id'}), 'Frozen D6 units packet has been modified')
    context = packet['environment_context']
    require(packet.get('context_sha256') == digest(context), 'D6 context digest mismatch')
    require(context.get('case_id') == packet.get('case_id'), 'D6 context case_id mismatch')
    validate_context(context, packet['coordinates'], {s for u in packet['units'] for s in u['source_room_ids']})
    dwelling_integrity.validate(packet)
    report = packet['spatial_validity']
    require(report.get('report_id') == digest({k: v for k, v in report.items() if k != 'report_id'}), 'Spatial validity report digest mismatch')
    require(set(report['units']) == {u['id'] for u in packet['units']}, 'Spatial validity report is missing unit entries')


def main():
    import argparse
    from pathlib import Path
    from .storage import read, write_once
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['requirements', 'generated', 'matching', 'context', 'output']:
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--area-ranges', type=Path)
    args = parser.parse_args()
    write_once(args.output, prepare(read(args.requirements), read(args.generated), read(args.matching),
                                   read(args.context), read(args.area_ranges) if args.area_ranges else None))


if __name__ == '__main__':
    main()
