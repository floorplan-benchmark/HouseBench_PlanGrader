"""Zero-supply certificate for complete reference scenes: internal material conflicts cannot create exterior daylight or ventilation.

Certifies only cases where strict lower and upper bounds coincide at zero. Retains original
conflict/unknown records without choosing materials or repairing openings.
"""
from copy import deepcopy
from preprocessing.frozen import digest


def certify(model, context, config):
    if (context.get('geometry_completeness') != 'complete'
        or context.get('obstacles_status') not in {'none','provided'}
        or context.get('semantics_complete') is not True
        or context.get('boundary_overrides')
        or context.get('open_courtyards')
        or context.get('boundary_mode') != 'independent_exposed_unit'
        or config['environment']['boundary_mode'] != 'independent_exposed_unit'
        or model.get('open_balcony_unit_ids')
        or model.get('empty_layout')
        or not model.get('units')
        or any(u.get('status') != 'valid' or u.get('layout_eligible') is False for u in model['units'])):
        return None
    # Only handle recognized internal material conflicts; never erase other missing-data issues.
    blocking=[i for i in model.get('issues',[]) if i.get('blocking_for')]
    allowed={'overlapping_explicit_apertures','overlapping_aperture_semantics_conflict',
             'overlapping_internal_apertures_outside_supply_scope'}
    conflicts=[i for i in model.get('issues',[]) if i.get('code') in allowed]
    if not conflicts or any(i.get('code') not in allowed for i in blocking):return None
    zones={z['id'] for z in model['zones']}
    supplied={o['id'] for o in context['openings']};covered=set();rows=[];unknown=[]
    for o in model['openings']:
        sources=set(o.get('source_ids',[]));covered.update(sources)
        if not sources or not sources<=supplied:return None
        status=o['status'];a=o.get('zone_a');b=o.get('zone_b')
        if status=='invalid':
            proof=o.get('geometry_validity',{})
            if (o.get('invalid_reason')!='confirmed_unusable_generated_opening'
                or proof.get('status')!='confirmed_unusable'
                or proof.get('source_geometry_preserved') is not True):return None
            basis='complete_geometry_confirms_no_through_opening'
        elif a in zones and b in zones and a!=b and o.get('host_role')=='interior':
            if status=='unknown':
                if (o.get('invalid_reason') not in allowed
                    or o.get('boundary_kind')!='explicit_through_wall_interior'
                    or not o.get('aperture')
                    or o.get('aperture',{}).get('external_face') is not None):return None
                unknown.append(o['id'])
            elif status!='valid':return None
            basis='verified_internal_interface_no_external_source'
        elif (status=='valid' and a in zones and b=='OUTSIDE' and o.get('kind')=='door'
              and o.get('role')=='entry' and o.get('glazed') is False
              and {'O1','O2'}<=set(o.get('ignored_for',[]))
              and config['ventilation']['entry_door']=='closed'):
            basis='frozen_closed_opaque_entry_door'
        else:
            # Any valid exterior window, glazed exterior door, open passage, or unknown exterior host rejects the zero-supply certificate.
            return None
        rows.append(dict(opening_id=o['id'],source_ids=sorted(sources),source_status=status,
                         zone_a=a,zone_b=b,basis=basis))
    if covered!=supplied or not unknown:return None
    proof=dict(schema='no_exterior_supply/1.0',status='proven_zero_lower_and_upper_bounds',
        packet_id=model['packet_id'],matching_id=model['matching_id'],
        geometry_completeness='complete',boundary_mode=model['boundary_mode'],
        roof='frozen_opaque_roof_covers_entire_reference_envelope',
        open_balcony_unit_ids=[],source_opening_ids=sorted(supplied),opening_audit=rows,
        preserved_internal_unknown_ids=sorted(unknown),
        preserved_conflict_diagnostics=deepcopy(conflicts),
        assumptions=dict(door_glazing_policy=config['construction']['door_glazing_policy'],
                         entry_door=config['ventilation']['entry_door'],
                         balcony_mode=config['construction']['balcony_mode']),
        bounds=dict(O1=dict(lower=0.,upper=0.),O2=dict(lower=0.,upper=0.)),
        interpretation='internal_transmittance_or_operability_cannot_supply_light_or_air_when_all_external_sources_are_proven_absent')
    proof['certificate_id']=digest(proof)
    return proof
