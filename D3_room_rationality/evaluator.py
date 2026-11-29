"""D3 objective evaluation (O1 functional area adequacy, O2 clear width coverage) and summarization."""
from pathlib import Path
import math
import hashlib
from preprocessing.room_units import validate
from preprocessing.frozen import digest
from preprocessing.geometry_rules import require
from preprocessing.storage import write_once
from .measures import area_parts, area_adequacy, width_coverage
from . import room_rules
from preprocessing.spatial_validity import check, explicitly_unclassified

PROTOCOL='D3/6.2-room-width-certified-coverage'
DEFAULT_CONFIG=dict(probe_steps=128,max_refinements=3,max_cells=4000000)


def room_count_gate(validity):
    """Count valid rooms strictly by spatial validity, independent of O1/O2 scores or polygon fragments."""
    rows=validity['units'];applicable=[uid for uid,r in rows.items() if r['applicable']]
    valid=[uid for uid in applicable if rows[uid]['status']=='valid']
    return dict(rule='minimum_two_spatially_valid_rooms/1.0',minimum_valid_rooms=2,
        applicable_room_count=len(applicable),valid_room_count=len(valid),valid_room_ids=valid,
        zeroed_room_ids=[uid for uid in applicable if rows[uid]['status'] in {'invalid','conflict'}],
        triggered=len(valid)<2,reason='fewer_than_two_valid_rooms' if len(valid)<2 else None,
        effect='D3_total_zero_skip_objective_measurement' if len(valid)<2 else 'normal_evaluation')


def aggregate(rows, criterion):
    applicable=[r[criterion] for r in rows if r['applicable'] and r[criterion]['status']!='not_applicable']
    # If no room falls within a criterion's scope, mark it not_applicable rather than awarding full marks; if neither applies, raise a precondition error.
    if not applicable:return dict(score=None,status='not_applicable',denominator=0,reason='no_room_in_criterion_scope')
    require(all(x['score'] is not None for x in applicable),f'{criterion} contains applicable units with unfinished scores',code='scoring_precondition_failed',metric=criterion)
    return dict(score=sum(x['score'] for x in applicable)/len(applicable),status='complete',denominator=len(applicable),numerator=sum(int(x['score']) for x in applicable))


def requirements(packet, validity):
    """Determine per-unit functional area and clear-width references uniformly without cross-room ranking."""
    unit=packet['coordinates']['unit']
    require(unit in room_rules.LENGTH_TO_M,f'D3 coordinate unit {unit!r} cannot be converted to meters',code='scoring_precondition_failed')
    factor=room_rules.LENGTH_TO_M[unit]
    maxima = {}
    result = {}
    for u in packet['units']:
        if not u['applicable']:
            continue
        if explicitly_unclassified(u):
            result[u['id']] = dict(groups={'unknown'}, area_m2=None, factor=factor,
                                   width_m=None, width=None, width_source='explicit_unclassified_zero', parts=[])
            continue
        groups = room_rules.functions(u)
        valid = validity['units'][u['id']]['status'] == 'valid'
        parts = area_parts(u, factor) if valid else []
        if valid:
            for role in sorted(groups & {'living', 'bedroom'}):
                value=sum(area for labels,area in parts if role in labels)
                if role not in maxima or value > maxima[role][0]:
                    maxima[role] = (value, u['id'])
        w, source = room_rules.width_requirement(groups)
        result[u['id']] = dict(groups=groups, area_m2=room_rules.area_requirement(groups),
                               factor=factor, width_m=w, width=w/factor, width_source=source, parts=parts)
    for rule in result.values():
        rule['maxima'] = maxima
        rule['area_applicable'] = rule['area_m2'] is not None or any(
            room_rules.AREA_CAP[g] in maxima for g in rule['groups'] & room_rules.AREA_CAP.keys())
    return result


def room_scores(packet,validity,config):
    gate=room_count_gate(validity);rows=[]
    need=requirements(packet,validity)
    for unit in packet['units']:
        row=dict(unit_id=unit['id'],functions=unit['functions'],applicable=unit['applicable'])
        if not unit['applicable']:
            row.update(O1=dict(score=None,status='not_applicable'),O2=dict(score=None,status='not_applicable'))
            row['validity']=validity['units'][unit['id']];rows.append(row);continue
        rule=need[unit['id']];row['function_groups']=sorted(rule['groups'])
        scope=dict(O1=rule['area_applicable'],O2=True)
        reference=dict(O1=dict(required_area_m2=rule['area_m2'],reference_semantics='functional_area_reference_not_regulatory_compliance'),
                       O2=dict(reference_width_m=rule['width_m'],reference_source=rule['width_source']))
        skipped = {role:room_rules.AREA_CAP[role] for role in rule['groups'] & room_rules.AREA_CAP.keys()
                   if room_rules.AREA_CAP[role] not in rule['maxima']}
        if skipped:
            row['area_caps_without_valid_reference'] = skipped
        out_of_scope=dict(score=None,status='not_applicable',
                          reason='no_valid_area_cap_reference' if skipped else 'function_not_in_criterion_scope')
        if gate['triggered']:
            for metric in ['O1','O2']:
                row[metric]=dict(score=0.,status='complete',score_semantics='dimension_gate_zero',raw_score=None,raw_status='not_computed',
                    override_reason=gate['reason'],**reference[metric]) if scope[metric] else dict(out_of_scope)
        elif validity['units'][unit['id']]['status'] in {'invalid','conflict'}:
            state=validity['units'][unit['id']]
            for metric in ['O1','O2']:
                row[metric]=dict(score=0.,status='complete',score_semantics='validity_constrained',raw_score=None,raw_status='not_computed',
                    override_reason=state['invalid_reason'] or 'inter_room_conflict',**reference[metric]) if scope[metric] else dict(out_of_scope)
        else:
            row['O1']=area_adequacy(unit,rule['area_m2'],rule['factor'],parts=rule['parts'],maxima=rule['maxima']) if scope['O1'] else dict(out_of_scope)
            row['O2'],_=width_coverage(unit,packet['axis'],rule['width'],config,unit_to_m=rule['factor']) if scope['O2'] else (dict(out_of_scope),None)
            for metric in ['O1','O2']:
                if scope[metric]:
                    for key,value in reference[metric].items():row[metric].setdefault(key,value)
            for metric in ['O1','O2']:
                if scope[metric]:row[metric].update(raw_score=row[metric]['score'],raw_status=row[metric]['status'],score_semantics='validity_constrained')
        row['validity']=validity['units'][unit['id']]
        rows.append(row)
    if gate['triggered']:
        criteria={k:dict(score=0.,status='complete',denominator=sum(r['applicable'] and r[k]['status']!='not_applicable' for r in rows), numerator=0,
                    score_semantics='dimension_gate_zero',override_reason=gate['reason']) for k in ['O1','O2']}
    else:
        criteria={k:aggregate(rows,k) for k in ['O1','O2']}
        require(any(c['status']=='complete' for c in criteria.values()),'No rooms in this floor plan fall within the area or clear-width evaluation scope',code='scoring_precondition_failed')
    return gate,rows,criteria


def objective(packet, output, config=None,validity_config=None):
    validate(packet); output=Path(output).resolve()
    require(not output.is_relative_to(Path(__file__).resolve().parent),'Cannot write results inside the D3 package directory')
    require(not output.exists() or not any(output.iterdir()),'Objective output must be a new empty directory')
    config=dict(DEFAULT_CONFIG if config is None else config)
    require(set(config)==set(DEFAULT_CONFIG),'Incomplete computation configuration fields')
    require(all(isinstance(v,int) and not isinstance(v,bool) for v in config.values()),'Grid configuration parameters must be integers')
    require(4<=config['probe_steps']<=256 and 0<=config['max_refinements']<=6 and config['max_cells']>0,'Grid configuration parameters are out of supported range')
    output.mkdir(parents=True,exist_ok=True)
    source_config=packet.get('source_validity_config')
    if source_config and validity_config is not None and any(len(u.get('source_room_ids',[]))>1 for u in packet['units']):
        require(validity_config==source_config,'Merged source validity tolerance is frozen; re-run preprocessing with the same matching_id before changing validity_config')
    validity=check(packet['units'],packet['coordinates'],packet.get('spatial_context'),validity_config if validity_config is not None else source_config)
    unresolved={uid:dict(reasons=r['reason_codes'],unknown_pairs=r['unknown_pair_ids']) for uid,r in validity['units'].items() if r['status']=='unknown'}
    if unresolved:
        write_once(output/'scoring_blockers.json',dict(status='scoring_precondition_failed',units=unresolved,spatial_validity=validity))
        require(False,f'Spatial scoring preconditions failed: {unresolved}',code='scoring_precondition_failed')
    gate,rows,criteria=room_scores(packet,validity,config)
    rules=room_rules.rules_record()
    result=dict(dimension_key='room_rationality',display_index=3,protocol_version=PROTOCOL,packet_id=packet['packet_id'],matching_id=packet['matching_id'],dimension_gate=gate,
                config=config,config_id=digest(config),rules=rules,rules_id=digest(rules),validity_config=validity['config'],validity_config_id=validity['config_id'],
                spatial_validity=validity,criteria=criteria,unit_results=rows)
    result['objective_id']=digest(result)
    write_once(output/'objective.json',result)
    return result


def summarize(objective_result, subjective=None, *, include_subjective=False):
    from plangrader.objective_summary import summarize_objective
    require(objective_result.get('objective_id')==digest({k:v for k,v in objective_result.items() if k!='objective_id'}),'Objective result digest mismatch: result has been modified')
    gate=objective_result.get('dimension_gate')
    if gate and gate['triggered']:
        require(gate==room_count_gate(objective_result['spatial_validity']),'Whole-dwelling zero gate is inconsistent with spatial validity evidence')
    base=dict(dimension_key='room_rationality',display_index=3,
              protocol_version=objective_result['protocol_version'],
              matching_id=objective_result['matching_id'],packet_id=objective_result['packet_id'],
              objective_id=objective_result['objective_id'],unit_results=objective_result['unit_results'],
              dimension_gate=gate)
    if include_subjective or subjective is not None:
        from subjective_evaluation.summary import summarize_with_subjective
        return summarize_with_subjective(objective_result,base,subjective,'D3')
    return summarize_objective(objective_result,base,'D3')
