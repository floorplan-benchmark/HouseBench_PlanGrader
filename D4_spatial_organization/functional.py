"""O1 functional support templates and O2 public-zone coherence; invalid rooms stay in denominators without serving as targets or bridges."""
import math
from collections import defaultdict
from preprocessing.geometry_rules import require
from .semantics import LIVING, PUBLIC, transition


def graph(packet):
    g = {c['id']: set() for c in packet['components']}
    for e in packet['adjacency']:
        a, b = e['components']; g[a].add(b); g[b].add(a)
    return g


def support(packet, functions):
    units = {u['id']: u for u in packet['units']}
    states = packet['spatial_validity']['units']
    g = graph(packet)
    by_unit = defaultdict(list)
    owner = {}
    for c in packet['components']:
        by_unit[c['unit_id']].append(c['id']); owner[c['id']] = c['unit_id']
    good = {u for u, s in states.items() if s['status'] == 'valid'}
    # Compatibility policy depends on all declared functions; an invalid declared dining room must not trigger a living-room fallback.
    declared_dining = sorted(uid for uid,u in units.items() if u['applicable'] and 'dining' in functions[uid])
    checks = []
    for uid, u in units.items():
        if not u['applicable']:
            continue
        f = functions[uid]; attrs = u.get('attributes', {})
        specs = []
        if 'kitchen' in f:
            specs.append(('cooking_dining', {'dining'}, True, True))
        if 'bedroom' in f:
            specs.append(('bedroom_sanitary', {'bathroom'}, False, True))
            specs.append(('bedroom_public_neighbor', PUBLIC | {'corridor'}, False, False))
        if 'balcony' in f:
            role = attrs.get('balcony_role', 'general')
            require(role in {'general', 'service', 'bedroom'}, 'Unknown balcony role', code='scoring_precondition_failed')
            target = {'kitchen', 'laundry'} if role == 'service' else {'bedroom', 'study'} if role == 'bedroom' else PUBLIC | {'bedroom', 'kitchen', 'laundry'}
            specs.append(('balcony_' + role, target, role == 'service', False))
        for name, target, composite, via in specs:
            living_proxy = name == 'cooking_dining' and not declared_dining
            if living_proxy:
                target,composite,via={'living'},False,False
            row = dict(unit_id=uid, template=name, score=0., witness=None,
                       reason='invalid_or_conflicting_room' if uid not in good else 'no_compatible_support')
            if name=='cooking_dining':
                row['support_policy']='adjacent_living_when_no_declared_dining' if living_proxy else 'declared_dining_function'
                row['declared_dining_unit_ids']=declared_dining
            candidates = [v for v in sorted(good) if functions[v] & target]
            if name == 'bedroom_public_neighbor':
                candidates = [v for v in candidates if units[v]['applicable'] and
                              (functions[v] & PUBLIC or transition(units[v], functions[v]))]
            if name == 'bedroom_sanitary':
                candidates = [v for v in candidates if units[v].get('attributes', {}).get('owner_id') in {None, uid}]
            if name == 'balcony_bedroom' and attrs.get('owner_id'):
                require(attrs['owner_id'] in units, 'Balcony owner room does not exist')
                candidates = [v for v in candidates if v == attrs['owner_id']]
            if uid in good:
                if composite and functions[uid] & target and len(by_unit[uid]) == 1:
                    row.update(score=1., witness=dict(mode='same_confirmed_composite', target=uid), reason=None)
                else:
                    for v in candidates:
                        if v == uid:
                            continue
                        for a in by_unit[uid]:
                            for b in by_unit[v]:
                                if b in g[a]:
                                    row.update(score=1., witness=dict(mode='adjacent', components=[a, b], target=v), reason=None)
                                    if living_proxy:row['witness']['target_role']='living_as_dining_proxy'
                                elif via:
                                    allowed = [h for h in sorted(g[a] & g[b]) if owner[h] in good and owner[h] not in {uid, v}
                                               and (functions[owner[h]] & PUBLIC or transition(units[owner[h]], functions[owner[h]]))]
                                    if allowed:
                                        row.update(score=1., witness=dict(mode='same_shared_neighbor', components=[a, allowed[0], b], target=v), reason=None)
                                if row['score']:
                                    break
                            if row['score']:
                                break
                        if row['score']:
                            break
            checks.append(row)
    return dict(status='complete' if checks else 'not_applicable',
                score=math.fsum(r['score'] for r in checks) / len(checks) if checks else None,
                denominator=len(checks), checks=checks)


def coherence(packet, functions):
    units = {u['id']: u for u in packet['units']}; states = packet['spatial_validity']['units']
    living = {u for u, f in functions.items() if units[u]['applicable'] and f & LIVING}
    if not living:
        return dict(status='not_applicable', score=None, denominator_area=0., groups=[])
    # Fixed occupancy areas of self-intersecting rooms are retained only in the denominator, without restoring quality credit.
    denom = math.fsum(states[u]['occupancy_area'] for u in living)
    if denom <= 0:
        return dict(status='complete', score=0., denominator_area=0., groups=[], reason='all_living_geometry_empty')
    allowed = {c['id']: c for c in packet['components'] if states[c['unit_id']]['status'] == 'valid'
               and (c['unit_id'] in living or transition(units[c['unit_id']], functions[c['unit_id']]))}
    g = graph(packet); remaining = set(allowed); groups = []
    while remaining:
        stack = [min(remaining)]; connected = set()
        while stack:
            node = stack.pop()
            if node in connected:
                continue
            connected.add(node); stack.extend((g[node] & set(allowed)) - connected)
        remaining -= connected
        area = math.fsum(allowed[n]['area'] for n in connected if allowed[n]['unit_id'] in living)
        groups.append(dict(components=sorted(connected), living_area=area))
    numerator = max((r['living_area'] for r in groups), default=0.)
    base = numerator / denom
    beds = {uid for uid, unit in units.items() if unit['applicable'] and 'bedroom' in functions[uid]}
    anchors = {uid for uid, unit in units.items() if unit['applicable'] and states[uid]['status'] == 'valid' and 'living' in functions[uid]}
    # Traverse outward from living anchors; independent bedrooms act only as terminals and cannot bridge two public zones.
    public = {cid for cid, c in allowed.items() if c['unit_id'] not in beds and
              (functions[c['unit_id']] & PUBLIC or transition(units[c['unit_id']], functions[c['unit_id']]))}
    reached = {cid for cid in public if allowed[cid]['unit_id'] in anchors}
    todo = list(reached)
    while todo:
        current = todo.pop()
        neighbors = (g[current] & public) - reached
        reached.update(neighbors)
        todo.extend(neighbors)
    parts = defaultdict(list)
    for c in packet['components']:
        parts[c['unit_id']].append(c['id'])
    linked = sorted(uid for uid in beds if states[uid]['status'] == 'valid' and parts[uid]
                    and all(g[cid] & reached for cid in parts[uid]))
    ratio = len(linked) / len(beds) if beds and anchors else None
    return dict(status='complete', score=base if ratio is None else base * ratio,
                public_group_score=base, bedroom_connection_ratio=ratio,
                connection_basis=('no_applicable_bedrooms' if not beds else
                                  'no_valid_living_anchor' if not anchors else 'independent_public_adjacency'),
                bedroom_ids=sorted(beds), linked_bedroom_ids=linked, living_anchor_ids=sorted(anchors),
                numerator_area=numerator, denominator_area=denom, groups=groups,
                denominator_basis='all_living_units_fixed_occupancy_area')
