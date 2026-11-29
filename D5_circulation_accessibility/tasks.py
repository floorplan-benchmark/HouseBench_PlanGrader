"""O1 per-space reachability and O2 staged independent life tasks; confirmed failures keep their denominator while unknowns are never silently zeroed."""
from itertools import product
import math
from copy import deepcopy
from .semantics import DESTINATIONS, independent_forbidden, make_tasks


def conjunction(states):
    return 'fail' if 'fail' in states else 'unknown' if 'unknown' in states else 'pass'


def disjunction(states):
    return 'pass' if 'pass' in states else 'unknown' if 'unknown' in states else 'fail'


def computationally_unresolved(value):
    if isinstance(value,dict):
        reason=str(value.get('reason',''))
        if 'budget' in reason or reason=='navigation_computation_incomplete':return True
        return any(computationally_unresolved(v) for v in value.values())
    if isinstance(value,list):return any(computationally_unresolved(v) for v in value)
    return False


def aggregate(rows, denominator_key):
    unknown=[r['id'] if 'id' in r else r['unit_id'] for r in rows if r['status']=='unknown']
    count=len(rows);passed=sum(r['status']=='pass' for r in rows)
    result=dict(status=('evaluation_error' if computationally_unresolved(rows) else 'scoring_precondition_failed') if unknown else 'complete' if count else 'not_applicable',
                score=passed/count if count and not unknown else None,numerator=passed,denominator=count,
                unknown_ids=unknown,denominator_basis=denominator_key)
    if not count:result['reason']='no_applicable_units_or_tasks'
    return result


class PathQueries:
    def __init__(self,scene,limit):
        self.scene=scene;self.limit=limit;self.count=0;self.cache={}

    def query(self,start,end,forbidden=()):
        key=(tuple(start),tuple(end),tuple(sorted(forbidden)))
        if key in self.cache:return deepcopy(self.cache[key])
        if self.count>=self.limit:
            return dict(status='unknown',reason='path_query_budget_exhausted',path=[],length=None)
        self.count+=1
        result=self.scene.query(start,end,forbidden_ids=tuple(sorted(forbidden)))
        self.cache[key]=deepcopy(result)
        return result


def space_reachability(packet,scene,queries,functions):
    states=packet['spatial_validity']['units'];rows=[];physical={}
    entry=scene.entry_result
    for u in packet['units']:
        uid=u['id'];valid=states[uid]['status']
        row=dict(unit_id=uid,status=None,reason=None,targets=[],paths=[],evidence_ids=[f'space:{uid}'])
        if not u['applicable']:
            row.update(status='fail',reason='predeclared_excluded_accessory')
        elif valid in {'invalid','conflict'}:
            row.update(status='fail',reason='invalid_or_conflicting_generated_space')
        elif entry['status']=='fail':
            row.update(status='fail',reason='entry_not_passable')
        elif valid!='valid':
            row.update(status='unknown',reason='spatial_validity_precondition_missing')
        else:
            target=scene.target_result(uid)
            row['targets']=deepcopy(target.get('targets',[]))
            if target['status']!='pass':
                row.update(status=target['status'],reason=target.get('reason','target_preparation_failed'))
            elif not row['targets']:
                row.update(status='fail',reason='room_cannot_hold_agent')
            elif entry['status']!='pass':
                row.update(status=entry['status'],reason='entry_not_passable' if entry['status']=='fail' else 'actual_entry_not_determined')
            else:
                for t in row['targets']:
                    paths=[queries.query(p,t['point']) for p in entry.get('points',[entry['point']])]
                    outcome=disjunction([p['status'] for p in paths]+(['unknown'] if entry.get('unresolved_entry_routes') else []))
                    witness=next((p for p in paths if p['status']==outcome),dict(reason='additional_primary_entry_routes_unresolved'))
                    row['paths'].append(dict(witness,target_id=t['id'],status=outcome,entry_route_alternatives=paths))
                status=conjunction([r['status'] for r in row['paths']])
                row.update(status=status,reason='all_body_targets_reachable' if status=='pass' else 'required_body_target_unreachable' if status=='fail' else 'required_target_query_unresolved')
        physical[uid]=deepcopy(row)
        if u['applicable'] and functions[uid]&DESTINATIONS:
            row['score']=1. if row['status']=='pass' else 0. if row['status']=='fail' else None
            rows.append(row)
    metric=aggregate(rows,'all_declared_independent_functional_units_excluding_circulation_only')
    # An empty delivery is a confirmed delivery failure, never a vacuous full score.
    if not rows and not any(u['applicable'] and u.get('geometry') for u in packet['units']):
        metric.update(status='complete',score=0.,reason='empty_delivery')
    metric['units']=rows
    metric['excluded_ids']=[u['id'] for u in packet['units'] if u['id'] not in {r['unit_id'] for r in rows}]
    return metric,physical


def _stage(scene,queries,units,functions,source_id,target_id,starts,ends,allow_ids,stage_id):
    forbidden=independent_forbidden(units,functions,allow_ids)
    results=[]
    for start,end in product(starts,ends):
        found=queries.query(start['point'],end['point'],forbidden)
        results.append(dict(source_target_id=start['id'],destination_target_id=end['id'],**found))
    status=conjunction([r['status'] for r in results]) if results else 'fail'
    return dict(id=stage_id,source_unit_id=source_id,target_unit_id=target_id,forbidden_ids=forbidden,
                allowed_endpoint_ids=sorted(allow_ids),status=status,queries=results,
                reason='verified_independent_connection' if status=='pass' else 'no_complete_independent_connection' if status=='fail' else 'independent_query_unresolved')


def life_tasks(packet,scene,queries,functions,physical,config):
    units=packet['units'];definitions=make_tasks(units,functions);byid={u['id']:u for u in units};rows=[]
    for definition in definitions:
        row=deepcopy(definition);tid=row['id'];uid=row['source_unit_id']
        # Candidates already proven unusable cannot introduce unknowns from missing role metadata.
        ambiguous=[vid for vid in row.get('ambiguous_candidate_unit_ids',[]) if physical[vid]['status']!='fail']
        row['ambiguous_candidate_unit_ids']=ambiguous
        row.update(status=None,reason=None,candidates=[],evidence_ids=[f'task:{tid}'])
        if physical[uid]['status']=='fail':
            row.update(status='fail',reason='source_space_not_physically_usable')
        elif row.get('role_unresolved'):
            row.update(status='unknown',reason='balcony_owner_or_role_not_determined')
        elif not row['candidate_unit_ids']:
            row.update(status='unknown' if row.get('ambiguous_candidate_unit_ids') else 'fail',
                       reason='service_role_not_determined' if row.get('ambiguous_candidate_unit_ids') else 'no_compatible_actual_output_target')
        else:
            budget_exhausted=False;unresolved_entry_routes=False
            for vid in row['candidate_unit_ids']:
                prerequisite=conjunction([physical[uid]['status'],physical[vid]['status']])
                if prerequisite!='pass':
                    row['candidates'].append(dict(id=f'{tid}:C{len(row["candidates"])+1:03d}',unit_ids=[uid,vid],status=prerequisite,stages=[],reason='candidate_not_in_verified_entry_usable_system'))
                    continue
                source_targets=physical[uid]['targets'];other_targets=physical[vid]['targets']
                entry_result=scene.entry_result
                if row['template']=='home_to_bedroom':
                    if entry_result.get('entry_system_evidence'):
                        entry_result=scene.entry_with_forbidden(independent_forbidden(units,functions,{vid}))
                    if entry_result['status']!='pass':
                        row['candidates'].append(dict(id=f'{tid}:C{len(row["candidates"])+1:03d}',unit_ids=[uid,vid],
                            status=entry_result['status'],stages=[],reason=entry_result['reason']))
                        continue
                    unresolved_entry_routes|=bool(entry_result.get('unresolved_entry_routes'))
                entry_roots=entry_result.get('points',[entry_result.get('point')])
                choices=list(product(other_targets,entry_roots)) if row['template']=='home_to_bedroom' else [(None,None)]
                for checkpoint,entry_point in choices:
                    if len(row['candidates'])>=config['max_candidates_per_task']:
                        budget_exhausted=True;break
                    candidate=dict(id=f'{tid}:C{len(row["candidates"])+1:03d}',unit_ids=[uid,vid],stages=[])
                    if row['template']=='home_to_bedroom':
                        # Maintain continuity through the same public checkpoint; stage 1 cannot traverse the target bedroom to reach the public zone.
                        entry=[dict(id='ENTRY',point=entry_point)]
                        first=_stage(scene,queries,units,functions,'ENTRY',vid,entry,[checkpoint],{vid},candidate['id']+':S1')
                        coverage=_stage(scene,queries,units,functions,vid,vid,[checkpoint],other_targets,{vid},candidate['id']+':S1_BODY')
                        second=_stage(scene,queries,units,functions,vid,uid,[checkpoint],source_targets,{vid,uid},candidate['id']+':S2')
                        candidate.update(checkpoint_id=checkpoint['id'],checkpoint_point=checkpoint['point'],stages=[first,coverage,second])
                    elif row['template'].startswith('balcony_'):
                        # For balcony tasks, the origin is a compatible functional room and the destination is the balcony itself.
                        candidate['stages']=[_stage(scene,queries,units,functions,vid,uid,other_targets,source_targets,{uid,vid},candidate['id']+':S1')]
                    else:
                        candidate['stages']=[_stage(scene,queries,units,functions,uid,vid,source_targets,other_targets,{uid,vid},candidate['id']+':S1')]
                    candidate['status']=conjunction([stage['status'] for stage in candidate['stages']])
                    candidate['reason']='all_stages_verified' if candidate['status']=='pass' else 'stage_failed' if candidate['status']=='fail' else 'stage_unresolved'
                    row['candidates'].append(candidate)
                    if candidate['status']=='pass':break
                if budget_exhausted or any(c['status']=='pass' for c in row['candidates']):break
            outcomes=[c['status'] for c in row['candidates']]
            if row['template']=='home_to_bedroom' and unresolved_entry_routes:outcomes.append('unknown')
            if budget_exhausted or row.get('ambiguous_candidate_unit_ids'):outcomes.append('unknown')
            status=disjunction(outcomes)
            selected=next((c['id'] for c in row['candidates'] if c['status']=='pass'),None)
            row.update(status=status,selected_candidate_id=selected,
                       reason='verified_complete_independent_task' if status=='pass' else 'all_compatible_candidates_proven_failed' if status=='fail' else 'candidate_budget_exhausted' if budget_exhausted else 'compatible_candidate_unresolved')
        row['score']=1. if row['status']=='pass' else 0. if row['status']=='fail' else None
        rows.append(row)
    metric=aggregate(rows,'one_per_activated_life_task_not_per_candidate')
    if not rows and not any(u['applicable'] and u.get('geometry') for u in units):
        metric.update(status='complete',score=0.,reason='empty_delivery')
    metric['tasks']=rows
    return metric
