"""Preserve native door regions that cannot yet be converted into wall apertures; candidate diagnostics do not create passages."""
from copy import deepcopy
from .geometry_rules import finite, geometry, require
from .frozen import digest

FIELD = 'unresolved_opening_observations'


def validate_observations(rows, room_ids=None, *, known_opening_ids=(), entry=None,
                          geometry_completeness=None, opening_resolution_status=None):
    require(isinstance(rows, list), 'unresolved_opening_observations must be a list')
    ids = set(known_opening_ids)
    allowed = {'id', 'kind', 'role', 'room_ids', 'source_room_ids', 'geometry', 'status',
               'basis', 'source_geometry_preserved', 'diagnostic'}
    for row in rows:
        require(isinstance(row, dict) and set(row) <= allowed,
                'Unresolved opening observation must not include host, wall-cut, passage, or confirmed-failure fields')
        oid = row.get('id')
        require(isinstance(oid, str) and oid and oid not in ids, 'Unresolved opening ID is missing or duplicated')
        ids.add(oid)
        require(row.get('kind') == 'door' and row.get('role') in {'entry', 'interior'},
                'Invalid kind or role for unresolved native door observation')
        require(row.get('status') == 'unresolved_native_area_projection'
                and row.get('source_geometry_preserved') is True
                and isinstance(row.get('basis'), str) and row['basis'].strip(),
                'Unresolved native door observation must preserve source provenance and explicit unresolved status')
        refs = row.get('room_ids')
        require(isinstance(refs, list) and refs
                and all(isinstance(x, str) and x for x in refs) and len(set(refs)) == len(refs),
                'Unresolved opening room_ids must be a non-empty list of unique strings')
        require(room_ids is None or set(refs) <= set(room_ids), 'Unresolved opening references an unknown room')
        if 'source_room_ids' in row:
            src = row['source_room_ids']
            require(isinstance(src, list) and src and all(isinstance(x, str) and x for x in src)
                    and len(src) == len(set(src)), 'Invalid source_room_ids in unresolved opening observation')
        # Parse-validate only; never make_valid, project, shift, select largest part, or rewrite coordinates.
        geometry(row.get('geometry'), allow_self_intersection=True)
        diagnostic = row.get('diagnostic')
        keys = {'reason', 'candidate_segment', 'candidate_width_m', 'displacement_m',
                'native_pixel_tolerance_m'}
        require(isinstance(diagnostic, dict) and set(diagnostic) <= keys
                and isinstance(diagnostic.get('reason'), str) and diagnostic['reason'].strip(),
                'Unresolved native door observation requires an isolated diagnostic object without passage claims')
        if 'candidate_segment' in diagnostic:
            line = diagnostic['candidate_segment']
            require(isinstance(line, (list, tuple)) and len(line) == 2
                    and all(isinstance(p, (list, tuple)) and len(p) == 2
                            and all(finite(v) for v in p) for p in line), 'candidate_segment must be a pair of finite 2D points')
        for key in keys - {'reason', 'candidate_segment'}:
            if key in diagnostic:
                require(finite(diagnostic[key]) and diagnostic[key] >= 0, 'Candidate diagnostic numeric values must be finite and non-negative')
    require(opening_resolution_status in {None,'complete','partial'}, 'Invalid opening_resolution_status')
    if opening_resolution_status is not None:
        require(opening_resolution_status==('partial' if rows else 'complete'), 'opening_resolution_status contradicts unresolved_opening_observations')
    if rows:
        if geometry_completeness is not None:
            require(opening_resolution_status=='partial' or
                    (opening_resolution_status is None and geometry_completeness=='partial'),
                    'Complete source observation and unresolved openings must be declared separately')
        if any(r['role'] == 'entry' for r in rows) and entry is not None:
            require(entry.get('status') != 'missing',
                    'An unresolved native entry cannot be treated as a confirmed missing door by declaration alone')
    return rows


def collect(generated, context):
    """Verify identical unresolved observations across generated payload and context, returning a detached copy."""
    context = context or {}
    supplied = context.get('visual_context', context)
    a = generated.get(FIELD)
    b = supplied.get(FIELD)
    if a is not None and b is not None:
        require(digest(a) == digest(b), 'Unresolved native door observations differ between generated payload and context')
    rows = a if a is not None else b
    if rows is None:
        validate_observations([],opening_resolution_status=supplied.get('opening_resolution_status'))
        return None
    refs = {r['id'] for r in generated['rooms']}
    validate_observations(rows, refs, known_opening_ids=[o['id'] for o in generated.get('openings', [])],
                          entry=generated.get('entrance') if a is not None else None)
    validate_observations(rows, refs, known_opening_ids=[o['id'] for o in supplied.get('openings', [])],
                          entry=supplied.get('entry'), geometry_completeness=supplied.get('geometry_completeness'),
                          opening_resolution_status=supplied.get('opening_resolution_status'))
    return deepcopy(rows)


def attach(packet, generated, context):
    rows = collect(generated, context)
    if rows is not None:
        packet[FIELD] = rows
        packet['opening_resolution_status']='partial' if rows else 'complete'


def validate_packet(packet):
    if FIELD in packet:
        refs = {s for u in packet['units'] for s in u['source_room_ids']}
        validate_observations(packet[FIELD], refs,opening_resolution_status=packet.get('opening_resolution_status'))
        for key in ('visual_context', 'circulation_context', 'environment_context'):
            context = packet.get(key) or {}
            if FIELD in context:
                require(digest(context[FIELD]) == digest(packet[FIELD]), 'Frozen unresolved native door observations mismatch between packet and context')
                validate_observations(context[FIELD], refs,
                    known_opening_ids=[o.get('id') for o in context.get('openings', [])],
                    entry=context.get('entry'), geometry_completeness=context.get('geometry_completeness'),
                    opening_resolution_status=context.get('opening_resolution_status'))
