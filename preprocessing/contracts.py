"""Model-agnostic unified requirement validation shared across preprocessing and scoring dimensions."""
from copy import deepcopy
from .geometry_rules import require, finite, geometry, ABSOLUTE, RELATIVE

def indexed(rows, label):
    require(isinstance(rows, list), f'{label} must be a list')
    result = {}
    for row in rows:
        require(isinstance(row, dict) and isinstance(row.get('id'), str) and row['id'], f'{label} items require a non-empty string id')
        require(row['id'] not in result, f'Duplicate id in {label}: {row["id"]}')
        require(isinstance(row.get('type'), str) and row['type'], f'{label} item is missing type')
        result[row['id']] = row
    return result


def area_rule(rule):
    require(isinstance(rule, dict), 'Area requirement must be an object', metric='O2')
    target = rule.get('target')
    if 'range' in rule:
        interval = rule['range']
        require(isinstance(interval, list) and len(interval) == 2 and all(finite(x) for x in interval),
                'Area range must contain finite lower and upper bounds', metric='O2')
        lower, upper = interval
        require(0 <= lower <= upper and upper > 0, 'Invalid area range', metric='O2')
        reference = target if target is not None else (lower+upper)/2
        require(finite(reference) and reference > 0, 'Reference area must be positive', metric='O2')
        if target is not None:
            require(lower <= target <= upper, 'Area target must lie within the explicit range', metric='O2')
        return lower, upper, reference
    require(finite(target) and target > 0, 'Area target must be positive', metric='O2')
    return target, target, target



def adjacency_modes(doc, edges):
    """Optional exhaustive per-edge adjacency semantics; each undirected room pair gets one vote in O5."""
    if 'adjacency_conditions' not in doc:
        return {}
    rows = doc['adjacency_conditions']
    require(isinstance(rows, list), 'adjacency_conditions must be a list', metric='O5')
    modes = {}
    for row in rows:
        require(isinstance(row, dict), 'Each adjacency condition must be an object', metric='O5')
        pair = row.get('pair')
        require(isinstance(pair, list) and len(pair) == 2 and all(isinstance(k, str) for k in pair),
                'Adjacency condition must reference two room IDs', metric='O5')
        key = tuple(sorted(pair))
        mode = row.get('mode')
        require(isinstance(mode, str) and mode in {'spatial', 'door', 'open', 'door_or_open',
                'door_and_open', 'adjacent_without_door'}, 'Unknown adjacency condition mode', metric='O5')
        require(key in edges and key not in modes, 'Adjacency condition contains an undeclared edge or duplicate room pair', metric='O5')
        modes[key] = mode
    require(set(modes) == edges, 'Adjacency conditions do not cover all declared room pairs', metric='O5')
    return modes


def requirements(doc, *, allow_no_metrics=False):
    """Inspect only requirements to determine applicable metrics K and validate schemas; never prune items based on generated outputs."""
    require(isinstance(doc, dict), 'Top-level requirements JSON must be an object')
    require(doc.get('schema') == 'd1_requirements/2.0', 'Unsupported requirements schema')
    rooms = indexed(doc.get('rooms', []), 'requirement rooms')
    flags = doc.get('room_type_count', False)
    require(isinstance(flags, bool), 'room_type_count must be a boolean')
    require(not flags or rooms, 'rooms cannot be empty when room_type_count is enabled', metric='O1')
    areas = {k: area_rule(v['area']) for k, v in rooms.items() if 'area' in v}
    positions = {k: v['absolute'] for k, v in rooms.items() if 'absolute' in v}
    require(all(x in ABSOLUTE for x in positions.values()), 'Invalid absolute position label', metric='O3')
    rels = {}
    require(isinstance(doc.get('relative', []), list), 'relative must be a list', metric='O4')
    require(isinstance(doc.get('adjacent', []), list), 'adjacent must be a list', metric='O5')
    inverse = dict(left='right', right='left', above='below', below='above',
                   **{'left-above':'right-below', 'right-below':'left-above',
                      'left-below':'right-above', 'right-above':'left-below',
                      'overlapping-center':'overlapping-center'})
    for item in doc.get('relative', []):
        require(isinstance(item, dict), 'Each relative entry must be an object', metric='O4')
        a, b, value = item.get('subject'), item.get('object'), item.get('relation')
        require(a in rooms and b in rooms and a != b and value in RELATIVE, 'Invalid subject, object, or relation label in relative constraint', metric='O4')
        require((a, b) not in rels or rels[(a, b)] == value, 'Contradictory relative direction requirements for the same ordered room pair', metric='O4')
        require((b, a) not in rels or rels[(b, a)] == inverse[value], 'Contradictory inverse relative direction requirements for reversed room pair', metric='O4')
        rels[a, b] = value
    edges = set()
    for pair in doc.get('adjacent', []):
        require(isinstance(pair, list) and len(pair) == 2 and all(x in rooms for x in pair) and pair[0] != pair[1],
                'Adjacency requirement must reference two distinct required rooms', metric='O5')
        edges.add(tuple(sorted(pair)))
    adjacency_modes(doc, edges)
    outline = doc.get('outline')
    if outline is not None:
        require(isinstance(outline, dict) and isinstance(outline.get('basis'), str) and outline['basis'], 'Outline requires a non-empty basis string', metric='O6')
        outline = (geometry(outline.get('geometry')), outline['basis'])
    entrance = doc.get('entrance')
    if entrance is not None:
        require(isinstance(entrance, dict) and entrance.get('kind') in {'line', 'area'},
                'Entrance requires line or area geometry; point entrances must be expanded to a doorway extent first', code='needs_data', metric='O7')
        require(isinstance(entrance.get('basis'), str) and entrance['basis'], 'Entrance requires a non-empty basis string', metric='O7')
        tolerance = entrance.get('position_tolerance_m', 0.05)
        require(finite(tolerance) and tolerance >= 0, 'Entrance position_tolerance_m must be a finite non-negative number of meters', metric='O7')
        entrance = (geometry(entrance.get('geometry'), entrance['kind']), entrance['kind'], entrance['basis'])
    enabled = [k for k, active in [('O1', flags and bool(rooms)), ('O2', areas), ('O3', positions),
               ('O4', rels), ('O5', edges), ('O6', outline is not None), ('O7', entrance is not None)] if active]
    require(enabled or allow_no_metrics, 'No applicable metrics enabled', code='no_applicable_metrics')
    return rooms, areas, positions, rels, edges, outline, entrance, enabled


GENERATED_SOURCES = {'network_prediction', 'native_postprocess', 'postprocessed_prediction', 'derived_from_generated_geometry'}
# Room geometry frame declared by requirements for O2-O4; defaults to net room geometry.
ROOM_FRAMES = {'net_room', 'wall_centerline'}


def room_frame(req, gen, enabled):
    """Return (frame, generated_area_basis). Frame is dictated solely by requirements, never selected per generated output."""
    frame = req.get('room_geometry_frame', 'net_room')
    require(frame in ROOM_FRAMES, f'Unknown room geometry frame: {frame}')
    b = gen.get('coordinates')
    if frame == 'net_room' or not set(enabled) & {'O2', 'O3', 'O4'}:
        return frame, b.get('area_basis') if isinstance(b, dict) else None
    meta = gen.get('centerline_frame')
    require(isinstance(meta, dict) and meta.get('schema') == 'centerline_frame/1.0',
            'Requirements specify wall_centerline frame, but generated output lacks centerline_frame', code='needs_data')
    require(meta.get('source') in GENERATED_SOURCES and all(isinstance(meta.get(k), str) and meta[k] for k in ['basis', 'area_basis']),
            'centerline_frame must specify source, basis, and area_basis', code='needs_data')
    return frame, meta['area_basis']


def check_coordinates(req, gen, enabled, generated_area_basis=None):
    if set(enabled) <= {'O1'}: return
    a, b = req.get('coordinates'), gen.get('coordinates')
    require(isinstance(a, dict) and isinstance(b, dict), 'Missing shared coordinate or scale declarations', code='needs_data')
    for key in ['frame_id', 'unit', 'x', 'y', 'scale_basis']:
        require(a.get(key) is not None and b.get(key) == a[key], f'Coordinate or scale mismatch: {key}', code='needs_data')
    require(a['unit'] == 'm' and a['x'] == 'right' and a['y'] == 'down', 'Protocol requires unit=m, x=right, and y=down')
    require(a['scale_basis'] not in {'unknown', ''}, 'Unknown scale_basis', code='needs_data')
    if 'O2' in enabled:
        if generated_area_basis is None: generated_area_basis = b.get('area_basis')
        require(a.get('area_basis') and a['area_basis'] == generated_area_basis, 'Room area_basis is missing or inconsistent', code='needs_data', metric='O2')


def apply_area_ranges(req, definitions):
    """Resolve external area_label ranges as room-area ratios without affecting explicit absolute area requirements."""
    require(isinstance(req, dict), 'Top-level requirements JSON must be an object')
    indexed(req.get('rooms', []), 'requirement rooms')
    result = deepcopy(req)
    labelled = [r for r in result.get('rooms', []) if 'area_label' in r.get('area', {})]
    if not labelled: return result
    require(isinstance(definitions, list) and definitions, 'Area-label requirements require an external area_ranges JSON list', code='needs_data', metric='O2')
    table = {}
    for row in definitions:
        require(isinstance(row, dict) and isinstance(row.get('area_label'), str), 'Each area_ranges entry requires a string area_label', metric='O2')
        require(row['area_label'] not in table, 'Duplicate area_label in area_ranges', metric='O2')
        lower, upper, _ = area_rule({'range': row.get('range')})
        require(0 <= lower <= upper <= 1, 'Area-label range must be a room-area ratio within [0, 1]', metric='O2')
        table[row['area_label']] = [lower, upper]
    for room in labelled:
        area = room['area'];label = area['area_label']
        require(label in table, f'No range definition found for area_label: {label}', code='needs_data', metric='O2')
        require('range' not in area and 'target' not in area, 'area_label cannot be combined with explicit range or target', metric='O2')
        room['area'] = dict(range=table[label], mode='ratio', denominator='sum_generated_room_areas')
    return result
