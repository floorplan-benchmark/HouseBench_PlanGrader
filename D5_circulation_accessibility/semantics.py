"""Fixed room functions and task roles; rooms are never renamed or reclassified as en-suite after path failure."""
from preprocessing.geometry_rules import require

VERSION = 'd5_functions/1.0'
GROUPS = {
    'living': ['living', 'livingroom', 'living_room', 'living room', 'lounge', 'family_room'],
    'dining': ['dining', 'diningroom', 'dining_room', 'dining room', 'alcove'],
    'kitchen': ['kitchen', 'cooking'],
    'bedroom': ['bedroom', 'masterroom', 'secondroom', 'guestroom', 'childroom', 'child room', 'master_room', 'master room', 'second room', 'guest room', 'master bedroom'],
    'bathroom': ['bathroom', 'bath', 'toilet', 'wc', 'washroom'],
    'study': ['study', 'studyroom', 'study room', 'office'],
    'corridor': ['corridor', 'hallway', 'hall', 'foyer', 'entrance', 'entry'],
    'balcony': ['balcony', 'terrace'],
    'laundry': ['laundry'],
    'storage': ['storage', 'closet', 'walk-in', 'wall-in'],
    'technical': ['equipment', 'technical', 'technical_room', 'utility'],
}
ALIASES = {alias: {kind} for kind, aliases in GROUPS.items() for alias in aliases}
ALIASES.update({
    'ldk': {'living', 'dining', 'kitchen'},
    'living_dining': {'living', 'dining'},
    'livingdining': {'living', 'dining'},
    'living_kitchen': {'living', 'kitchen'},
    'livingdiningkitchen': {'living', 'dining', 'kitchen'},
    'living_dining_kitchen': {'living', 'dining', 'kitchen'},
    'other': {'unknown'},
    'unknown': {'unknown'},
})
PUBLIC = {'living', 'dining'}
PUBLIC_POSITION = PUBLIC | {'corridor'}
DESTINATIONS = set(GROUPS) - {'corridor'}
DESTINATIONS.add('unknown')


def classify(units):
    result = {}
    ids = {u['id'] for u in units}
    for u in units:
        values = set()
        for label in u['functions']:
            key = label.strip().lower()
            values.update(ALIASES.get(key, {'unknown'}))
        attrs = u.get('attributes', {})
        owner = attrs.get('owner_id')
        require(owner is None or isinstance(owner, str) and owner in ids, 'Ownership relation references a non-existent unit')
        result[u['id']] = values
    owners = {u['id']: u.get('attributes', {}).get('owner_id') for u in units}
    for uid in owners:
        chain = set()
        node = uid
        while node is not None:
            require(node not in chain, 'Cycle detected in unit ownership hierarchy; transit permissions cannot depend on file order')
            chain.add(node)
            node = owners[node]
    return result


def public_position(unit, funcs):
    attrs = unit.get('attributes', {})
    return bool(funcs & PUBLIC_POSITION) and not funcs & {'bedroom', 'bathroom', 'technical'} and attrs.get('access') != 'private' and not attrs.get('owner_id')


def independent_forbidden(units, functions, allowed_ids):
    """Only stage source/target units and explicitly declared owner-transition spaces are exempt."""
    allowed = set(allowed_ids)
    changed = True
    while changed:
        changed = False
        for u in units:
            attrs = u.get('attributes', {})
            if (u['id'] not in allowed and attrs.get('owner_id') in allowed and attrs.get('transition_for_owner') is True and u.get('attributes_basis')
                    and functions[u['id']] & {'corridor', 'storage'} and not functions[u['id']] & {'bedroom', 'bathroom', 'technical'}):
                allowed.add(u['id'])
                changed = True
    blocked = set()
    for u in units:
        uid = u['id']
        attrs = u.get('attributes', {})
        if uid in allowed:
            continue
        if functions[uid] & {'bedroom', 'bathroom', 'technical'} or attrs.get('access') == 'private' or attrs.get('owner_id'):
            blocked.add(uid)
    return sorted(blocked)


def sanitary_compatible(unit, source_id=None):
    attrs = unit.get('attributes', {})
    owner = attrs.get('owner_id')
    # Without ownership metadata, treat bathrooms as shared up front; never change roles after a path fails.
    return owner == source_id if owner else attrs.get('access') != 'private' and attrs.get('bathroom_role') not in {'ensuite', 'private'}


def make_tasks(units, functions):
    """Build task list solely from output room functions, retaining source units even if they lack targets or geometry."""
    active = [u for u in units if u['applicable']]
    byid = {u['id']: u for u in units}
    rows = []
    public = [u['id'] for u in active if public_position(u, functions[u['id']])]
    dining = [u['id'] for u in active if 'dining' in functions[u['id']]]
    fallback = [u['id'] for u in active if functions[u['id']] & PUBLIC and public_position(u, functions[u['id']])]
    baths = [u for u in active if 'bathroom' in functions[u['id']]]
    def add(template, unit, candidates, **extra):
        rows.append(dict(id=f'T{len(rows)+1:03d}', template=template, source_unit_id=unit['id'], candidate_unit_ids=sorted(set(candidates)), **extra))
    for unit in sorted(active, key=lambda u: u['id']):
        uid = unit['id']
        f = functions[uid]
        attrs = unit.get('attributes', {})
        if 'bedroom' in f:
            add('home_to_bedroom', unit, [x for x in public if x != uid], candidate_role='public_checkpoint')
            ambiguous = [u['id'] for u in baths if not u.get('attributes', {}).get('owner_id')
                         and (u.get('attributes', {}).get('access') == 'private' or u.get('attributes', {}).get('bathroom_role') in {'ensuite', 'private'})]
            add('bedroom_sanitary', unit, [u['id'] for u in baths if sanitary_compatible(u, uid)], candidate_role='sanitary_target', ambiguous_candidate_unit_ids=ambiguous)
        if 'kitchen' in f:
            compatible = []
            ambiguous = []
            for vid in dining:
                target = byid[vid]
                owner = target.get('attributes', {}).get('owner_id')
                if public_position(target, functions[vid]) or vid == uid or owner and owner in {uid, attrs.get('owner_id')}:
                    compatible.append(vid)
                elif not owner and target.get('attributes', {}).get('access') == 'private':
                    ambiguous.append(vid)
            add('cooking_dining', unit, compatible if dining else fallback, candidate_role='dining_target', target_basis='explicit_dining' if dining else 'shared_living_fallback', ambiguous_candidate_unit_ids=ambiguous)
        if f & PUBLIC and public_position(unit, f):
            add('public_sanitary', unit, [u['id'] for u in baths if sanitary_compatible(u)], candidate_role='shared_sanitary_target')
        if 'balcony' in f:
            role = attrs.get('balcony_role', 'general')
            require(role in {'general', 'public', 'service', 'bedroom', 'private'}, f'Unknown balcony role: {role}', code='scoring_precondition_failed')
            if role in {'bedroom', 'private'}:
                candidates = [attrs['owner_id']] if attrs.get('owner_id') else []
                unresolved = not candidates or not functions[candidates[0]] & {'bedroom'}
            elif role == 'service':
                candidates = [attrs['owner_id']] if attrs.get('owner_id') else [u['id'] for u in active if functions[u['id']] & {'kitchen', 'laundry'}]
                unresolved = bool(attrs.get('owner_id')) and not functions[attrs['owner_id']] & {'kitchen', 'laundry'}
            elif role == 'public':
                candidates = [attrs['owner_id']] if attrs.get('owner_id') else fallback
                unresolved = bool(attrs.get('owner_id')) and attrs['owner_id'] not in fallback
            else:
                # When balcony role is unspecified, apply the fixed broad compatibility set without assuming laundry use.
                candidates = [attrs['owner_id']] if attrs.get('owner_id') else [u['id'] for u in active if functions[u['id']] & {'bedroom', 'kitchen', 'laundry', 'study'} or u['id'] in fallback]
                unresolved = False
            add('balcony_' + role, unit, [x for x in candidates if x != uid], candidate_role='compatible_origin', role_unresolved=unresolved)
    return rows
