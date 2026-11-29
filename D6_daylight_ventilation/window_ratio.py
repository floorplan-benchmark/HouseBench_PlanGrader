"""O1 glazed aperture area proxy: direct exterior windows and serial/shared constraints through enclosed balconies (no illuminance simulation)."""
from .apertures import interfaces, optical, area, net_area
from .opening_allocation import physical_resources,solve_budget,AllocationError
from .room_rules import reference_details
from shapely.geometry import shape


def _lighting(rows, excluded_below_m):
    """Clip only glazed area below 0.5 m while preserving planar location and source vertical geometry."""
    result = []
    for r in rows:
        sill = max(r['sill_m'], excluded_below_m)
        if r['head_m'] > sill: result.append(dict(r, sill_m=sill))
    return result


def evaluate(model, config):
    rule = config['window_ratio']; required = rule['minimum_ratio']; rows = []
    eligible = [u for u in model['units'] if u.get('score_daylight')]
    failed = [u for u in eligible if u.get('layout_eligible') is False or u.get('status') in {'invalid', 'empty', 'failed'}]
    if eligible and not (model.get('dwelling_integrity', {}).get('whole_dwelling_failed') or model.get('empty_layout') or len(failed) == len(eligible)):
        # As in O2, unresolved opening or room geometry must not be treated as missing windows.
        # This metric quantifies aperture area only without simulating illuminance inside invalid rooms.
        # Keep diagnostics for physical unknowns confined to already-zeroed rooms without contaminating valid windows;
        # any unknown opening still touching a valid room continues to block scoring.
        failed_ids={u['id'] for u in model['units'] if u.get('layout_eligible') is False or u.get('status') in {'invalid','empty','failed'}}
        failed_sources={rid for u in model['units'] if u['id'] in failed_ids for rid in u.get('source_room_ids',[u['id']])}|failed_ids
        excluded_openings={o['id'] for o in model['openings'] if o.get('invalid_reason')=='invalid_nonempty_host_geometry'
            and o.get('declared_room_ids') and set(o['declared_room_ids'])<=failed_sources}
        def irrelevant(issue):
            if issue['code']=='invalid_nonempty_geometry_physics_unresolved':
                return bool(issue.get('unit_ids')) and set(issue['unit_ids'])<=failed_ids
            if issue['code']=='invalid_nonempty_opening_interface':
                return bool(issue.get('opening_ids')) and set(issue['opening_ids'])<=excluded_openings
            return False
        blocking = [i['code'] for i in model.get('issues', []) if 'O1' in i.get('blocking_for', []) and not irrelevant(i)]
        unknown = [u['id'] for u in model['units'] if u.get('status') == 'unknown']
        openings = [o['id'] for o in model['openings'] if o['status'] == 'unknown' and 'O1' not in o.get('ignored_for', []) and o['id'] not in excluded_openings]
        if blocking or unknown or openings:
            return dict(status='scoring_precondition_failed', score=None, reason='window_or_room_geometry_unresolved',
                        issues=dict(blocking=blocking, unknown_units=unknown, unknown_openings=openings),
                        unit_results=[dict(unit_id=u['id'], status='confirmed_failure', score=0.) for u in failed])
    targets={}
    for unit in eligible:
        if unit in failed:continue
        floor=net_area(model,unit['id'])
        zones={z['id']:shape(z['geometry']).area for z in model['zones'] if z['unit_id']==unit['id']}
        if floor<=0 or not zones or sum(zones.values())<=0:
            return dict(status='scoring_precondition_failed',score=None,reason='valid_floor_and_air_components_required',unit_results=[])
        need=floor*required
        targets[unit['id']]=dict(required_m2=need,room_area_m2=floor,rate=required,
            zone_demands={z:need*a/sum(zones.values()) for z,a in zones.items()})
    try:
        resources,balconies=physical_resources(model,set(targets),metric='O1',excluded_below_m=rule['excluded_below_m'])
        allocation=solve_budget(resources,targets,balconies,reserve_balcony_area=False)
    except (ValueError,AllocationError) as exc:
        return dict(status='evaluation_error' if isinstance(exc,AllocationError) else 'scoring_precondition_failed',
                    score=None,reason=str(exc),unit_results=[])
    allocation.update(version='shared_optical_area_proxy/1.0',
        interpretation='conservative serial/shared aperture-area proxy; not optical flux conservation, illuminance or code compliance',
        balcony_area_reserve=False,reference_threshold=required)
    for unit in model['units']:
        if not unit.get('score_daylight'): continue
        row = dict(unit_id=unit['id'], functions=unit.get('functions', []), required_ratio=required,
                   reference_details=reference_details(unit.get('functions',[])))
        if unit.get('layout_eligible') is False or unit.get('status') in {'invalid', 'empty', 'failed'}:
            row.update(status='confirmed_failure', score=0., meets_requirement=False, window_area_m2=0., floor_area_m2=None, ratio=0.)
            rows.append(row); continue
        direct, balconies = interfaces(model, unit['id'], optical)
        openings = list(direct); via = []
        for bid, inner in balconies.items():
            # An enclosed balcony must itself have exterior glazing for inner glazed interfaces to count; never borrow another room's window.
            if interfaces(model, bid, optical)[0]: openings.extend(inner); via.append(bid)
        window = area(_lighting(openings, rule['excluded_below_m']))
        floor = net_area(model, unit['id']);q=allocation['scores'][unit['id']]
        credited=q*floor*required;ratio=credited/floor
        row.update(status='complete', window_area_m2=window, available_inner_and_direct_area_m2=window,
                   credited_window_area_m2=credited,floor_area_m2=floor, ratio=ratio,
                   unconstrained_inner_ratio=window/floor,score=q, meets_requirement=q>=1-1e-8,
                   score_semantics='reference_opening_area_adequacy_not_regulatory_pass',
                   opening_ids=sorted({o['id'] for o in openings}), via_balcony_ids=sorted(via))
        rows.append(row)
    excluded = [dict(unit_id=u['id'], functions=u.get('functions', []), reason='outside_frozen_window_ratio_scope')
                for u in model['units'] if not u.get('score_daylight')]
    if not rows: return dict(status='not_applicable', score=None, unit_results=[], excluded_units=excluded, reason='no_window_ratio_scope_units')
    return dict(status='complete', score=sum(r['score'] for r in rows) / len(rows),allocation_certificate=allocation,
                pass_rate=sum(r['meets_requirement'] for r in rows) / len(rows), method=rule['method'],
                score_rule=dict(id=rule['score_rule'], basis=rule['basis'], minimum_ratio=required,
                                excluded_below_m=rule['excluded_below_m'], scope=rule['scope']),
                unit_results=rows, excluded_units=excluded, reason=None,
                limitations=['opening-area proxy, not daylight factor or illuminance',
                    'indirect balcony rule is a benchmark proxy, not a statutory min-area formula',
                    'open-balcony overhang and room depth are not simulated'])
