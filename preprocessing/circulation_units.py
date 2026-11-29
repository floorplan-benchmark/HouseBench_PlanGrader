"""Freeze D5 (circulation) units and actual opening context; never reads model files, re-matches, or repairs designs."""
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

VERSION = 'd5_units/1.0'
CONTEXT_VERSION = 'd5_context/1.0'


def validate_context(context, coordinates, room_ids):
    from .unresolved_openings import validate_observations, FIELD
    if FIELD in context or 'opening_resolution_status' in context:
        validate_observations(context.get(FIELD,[]), room_ids,
            known_opening_ids=[o.get('id') for o in context.get('openings', [])],
            entry=context.get('entry'), geometry_completeness=context.get('geometry_completeness'),
            opening_resolution_status=context.get('opening_resolution_status'))
    require(context.get('schema') == CONTEXT_VERSION, 'd5_context/1.0 schema is required')
    require(context.get('coordinates') == coordinates, 'D5 context coordinates do not match generated layout')
    require(coordinates.get('unit') == 'm', 'D5 coordinates must use unit m')
    require(context.get('semantics_complete') is True, 'Functional semantics must be declared complete by the adapter')
    require(context.get('separator_mode') in {'room_boundaries', 'provided'}, 'Missing or invalid separator_mode')
    require(context.get('obstacles_status') in {'none', 'provided', 'unknown'}, 'Missing or invalid obstacles_status')
    require(context.get('opening_scope') in {'interior_and_entry', 'entry_only', 'none'}, 'Missing or invalid opening_scope')
    require(context.get('geometry_completeness') in {'complete', 'partial', 'unknown'}, 'Missing or invalid geometry_completeness')
    require(context.get('basis'), 'Circulation context requires a non-empty basis')
    ids = set()
    for field, kind in [('separators', 'line'), ('walls', None), ('fixed_obstacles', None)]:
        require(isinstance(context.get(field), list), field + ' must be an explicit list')
        for row in context[field]:
            require(isinstance(row.get('id'), str) and row['id'] and row['id'] not in ids, 'Duplicate or missing circulation geometry ID')
            ids.add(row['id'])
            if kind:
                geometry(row.get('geometry'), kind)
            else:
                geometry(row.get('geometry'))
    require(context['obstacles_status'] != 'none' or not context['fixed_obstacles'], 'Fixed obstacles conflict with obstacles_status=none')
    opening_ids = set()
    require(isinstance(context.get('openings'), list), 'openings must be a list')
    for row in context['openings']:
        oid = row.get('id')
        require(isinstance(oid, str) and oid and oid not in ids, 'Duplicate or missing opening ID')
        ids.add(oid); opening_ids.add(oid)
        require(row.get('kind') in {'door', 'open_passage', 'window'}, 'Invalid opening kind')
        require(row.get('role') in {'interior', 'entry'} or (row.get('kind')=='window' and row.get('role')=='exterior'), 'Invalid opening role')
        segment = row.get('segment')
        require(isinstance(segment, (list, tuple)) and len(segment) == 2
                and all(isinstance(p, (list, tuple)) and len(p) == 2 and all(finite(x) for x in p) for p in segment),
                'Opening segment must be a pair of finite 2D endpoints')
        # Explicit zero-width outputs are preserved as passage-failure evidence and must not be dropped from input.
        if segment[0] != segment[1]:
            geometry(dict(type='LineString', coordinates=segment), 'line')
        require(row.get('width_status') in {'known', 'unknown'}, 'Missing or invalid opening width_status')
        if row['width_status'] == 'known':
            require(finite(row.get('effective_width')) and row['effective_width'] >= 0, 'effective_width must be finite and non-negative')
            a, b = row['segment'][0], row['segment'][-1]
            require(row['effective_width'] <= hypot(b[0]-a[0], b[1]-a[1]) + 1e-8, 'effective_width cannot exceed opening segment length')
        else:
            require(row.get('effective_width') is None, 'effective_width must be null when width_status is unknown')
        require(row.get('basis'), 'Opening requires a non-empty basis')
        refs = row.get('room_ids', [])
        require(isinstance(refs, list) and set(refs) <= set(room_ids), 'Opening references an unknown generated room')
        unusable_opening_evidence(row,geometry_completeness=context['geometry_completeness'])
    entry = context.get('entry', {})
    require(entry.get('status') in {'provided', 'missing', 'unknown'}, 'Missing or invalid entry status')
    require(entry.get('basis'), 'Entry requires a non-empty basis')
    if entry['status'] == 'provided':
        require(entry.get('opening_id') in opening_ids, 'Entry references an unknown opening ID')
        selected = next(o for o in context['openings'] if o['id'] == entry['opening_id'])
        require(selected['role'] == 'entry' and selected['kind'] != 'window', 'Entry cannot reference a window or interior door')


def prepare(req, gen, matching, context, area_ranges=None, validity_config=None):
    validate_frozen(matching, req, gen, area_ranges)
    require(context.get('case_id') == gen['case_id'], 'D5 context case_id does not match generated layout')
    require(gen.get('opening_category') in {'none', 'doors', 'doors_windows'}, 'Generated payload is missing a valid opening_category')
    require(isinstance(gen.get('opening_evidence'), dict), 'Generated payload is missing opening_evidence')
    rooms = {r['id']: r for r in gen['rooms']}
    require(len(rooms) == len(gen['rooms']), 'Duplicate generated room ID')
    validate_context(context, gen['coordinates'], rooms)
    require(gen['opening_category'] != 'none' or context['opening_scope'] == 'none', 'opening_category=none cannot declare circulation openings')
    evidence=gen['opening_evidence']
    if 'supports_doors' in evidence or 'supports_windows' in evidence:
        sd,sw=evidence.get('supports_doors'),evidence.get('supports_windows')
        require(type(sd) is bool and type(sw) is bool and (not sw or sd),'Invalid door/window capability flags')
        require(gen['opening_category']==('doors_windows' if sw else 'doors' if sd else 'none'),'opening_category conflicts with supports_doors/supports_windows flags')
    require(gen['opening_category']!='none' or not context['openings'],'opening_category=none conflicts with non-empty openings')
    require(gen['opening_category']!='doors' or all(o['kind']!='window' for o in context['openings']),'opening_category=doors cannot export window openings')
    require(context['opening_scope']!='entry_only' or all(o['role']=='entry' or o['kind']=='window' for o in context['openings']),'opening_scope=entry_only cannot include interior doors or open passages')
    definitions = context.get('units')
    if definitions is None:
        definitions = [dict(id=uid, source_room_ids=[uid], functions=[r['type']], applicable=True, role='room')
                       for uid, r in rooms.items()]
    require(isinstance(definitions, list), 'Evaluation units must be a list')
    units, seen, unit_ids = [], set(), set()
    for spec in definitions:
        uid, sources = spec.get('id'), spec.get('source_room_ids')
        require(isinstance(uid, str) and uid and uid not in unit_ids, 'Duplicate or missing unit ID')
        require(isinstance(sources, list) and sources and len(sources) == len(set(sources))
                and set(sources) <= set(rooms) and not seen.intersection(sources), 'Unit source_room_ids are missing, duplicated, or reference unknown rooms')
        require(type(spec.get('applicable')) is bool, 'Unit applicability must be declared as a boolean')
        if not spec['applicable']:
            require(spec.get('role') == 'excluded_accessory' and spec.get('exclusion_basis'), 'Excluded accessory units require role=excluded_accessory and exclusion_basis')
        if len(sources) > 1:
            require(spec.get('merge_reason') == 'auxiliary_split' and spec.get('merge_basis'), 'Merging multiple source rooms is allowed only for auxiliary_split with merge_basis')
        functions = spec.get('functions')
        require(isinstance(functions, list) and functions and all(isinstance(x, str) and x for x in functions), 'Unit functions must be a non-empty list of non-empty strings')
        raw = [deepcopy(rooms[s]['geometry']) for s in sources]
        poly,source_report=inspect_sources(raw,sources,gen['coordinates'],validity_config)
        reason=source_report['invalid_reason'];invalid=bool(reason)
        attrs = deepcopy(spec.get('attributes', {}))
        require(isinstance(attrs, dict), 'Unit attributes must be a dictionary')
        require(not attrs or spec.get('attributes_basis'), 'Unit attributes (such as ensuite or private balcony) require attributes_basis')
        units.append(dict(id=uid, source_room_ids=sources, functions=functions,
                          geometry=None if invalid or poly.is_empty else mapping(poly), raw_geometry=raw,source_integrity=source_report,
                          invalid_reason=reason, applicable=spec['applicable'], role=spec.get('role', 'room'),
                          attributes=attrs, attributes_basis=spec.get('attributes_basis')))
        seen.update(sources); unit_ids.add(uid)
    require(seen == set(rooms), 'All generated units must be retained, including empty slots and unmatched instances')
    from .numerical_components import attach_unit
    for unit in units:attach_unit(unit,gen)
    unit_lineage.resolve_owners(units,unit_lineage.build(units))
    for unit in units:
        attrs = unit['attributes']
        if attrs.get('owner_id') is not None:
            require(isinstance(attrs['owner_id'], str) and attrs['owner_id'] in unit_ids, 'owner_id must reference an existing evaluation unit')
        if 'transition_for_owner' in attrs:
            require(type(attrs['transition_for_owner']) is bool, 'transition_for_owner must be a boolean')
        # Preserve semantic uncertainty when private/ensuite omits owner_id; never guess ownership from IDs.
    lineage=unit_lineage.build(units)
    unit_lineage.resolve_owners(units,lineage)
    scope = unit_lineage.spatial_context(context.get('spatial_context'),lineage) or {}
    floors = {v.get('floor_id', scope.get('single_floor_id')) for v in scope.get('rooms', {}).values()}
    floors.add(scope.get('single_floor_id'))
    require(len(floors - {None}) <= 1, 'D5 supports single-floor 2D evaluation only')
    validity = check(units, gen['coordinates'], scope, validity_config)
    packet = dict(unit_lineage=lineage,schema=VERSION, case_id=gen['case_id'], matching_id=matching['matching_id'],
                  input_digests=input_digests(req, gen, area_ranges), context_sha256=digest(context),
                  coordinates=deepcopy(gen['coordinates']), scale_quality=context.get('scale_quality', 'unknown'),
                  opening_category=gen['opening_category'], opening_evidence=deepcopy(gen['opening_evidence']),
                  units=units, spatial_validity=validity, circulation_context=deepcopy(context))
    packet['dwelling_integrity'] = dwelling_integrity.check(gen, units, validity, context)
    from .unresolved_openings import attach
    attach(packet, gen, context)
    packet['packet_id'] = digest(packet)
    return packet


def validate(packet):
    from .unresolved_openings import validate_packet
    validate_packet(packet)
    require(packet.get('schema') == VERSION and packet.get('matching_id'), 'Missing frozen D5 units packet or matching_id')
    validate_source_units(packet['units'],packet['coordinates'],packet['spatial_validity']['config'])
    if packet.get('unit_lineage'):unit_lineage.validate(packet['unit_lineage'],packet['units'])
    require(packet.get('packet_id') == digest({k: v for k, v in packet.items() if k != 'packet_id'}), 'Frozen D5 units packet has been modified')
    context = packet['circulation_context']
    require(packet.get('context_sha256') == digest(context), 'D5 context digest mismatch')
    require(context.get('case_id') == packet.get('case_id'), 'D5 context case_id mismatch')
    validate_context(context, packet['coordinates'], {s for u in packet['units'] for s in u['source_room_ids']})
    dwelling_integrity.validate(packet)
    report = packet['spatial_validity']
    require(report.get('report_id') == digest({k: v for k, v in report.items() if k != 'report_id'}), 'Spatial validity report digest mismatch')
    require(set(report['units']) == {u['id'] for u in packet['units']}, 'D5 spatial validity report is missing unit entries')


def main():
    import argparse
    from pathlib import Path
    from .storage import read, write_once
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ['requirements', 'generated', 'matching', 'context', 'output']:
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--area-ranges', type=Path)
    args = parser.parse_args()
    write_once(args.output, prepare(read(args.requirements), read(args.generated), read(args.matching),
                                   read(args.context), read(args.area_ranges) if args.area_ranges else None))


if __name__ == '__main__':
    main()
