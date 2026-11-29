"""D5 objective evaluation and summarization on unified frozen protocols."""
from pathlib import Path
from copy import deepcopy
import hashlib
import math
from preprocessing.frozen import digest
from preprocessing.geometry_rules import require
from preprocessing.storage import write_once
from preprocessing.circulation_units import validate
from .config import configuration, VERSION
from .semantics import classify, VERSION as FUNCTION_VERSION, DESTINATIONS, make_tasks
from preprocessing.dwelling_integrity import analysis_packet
from .navigation import CirculationScene
from .tasks import PathQueries, space_reachability, life_tasks


def _without_score(value):
    if isinstance(value,dict):return {k:_without_score(v) for k,v in value.items() if k not in {'score','numerator','denominator'}}
    if isinstance(value,list):return [_without_score(v) for v in value]
    return deepcopy(value)


def _evidence(packet,obj):
    rows=[dict(id='entry',kind='entry_result',value=deepcopy(obj['entry_result'])),
          dict(id='agent',kind='agent_configuration',value=dict(radius_m=obj['config'].get('agent_radius_m'),basis=obj['config'].get('agent_basis'),scale_quality=packet['scale_quality'],contact_policy=obj['config'].get('contact_policy'))),
          dict(id='openings',kind='verified_openings',value=deepcopy(obj.get('navigation_evidence',{}).get('openings',[]))),
          dict(id='validity',kind='spatial_validity',value=dict(deepcopy(packet['spatial_validity']),dwelling_integrity=deepcopy(packet['dwelling_integrity'])))]
    for row in obj['criteria']['O1'].get('units',[]):
        rows.append(dict(id=f'space:{row["unit_id"]}',kind='space_reachability',value=_without_score(row)))
    for row in obj['criteria']['O2'].get('tasks',[]):
        rows.append(dict(id=f'task:{row["id"]}',kind='independent_life_task',value=_without_score(row)))
    return rows


def evaluate(packet, config=None):
    validate(packet)
    category=packet['opening_category'];context=packet['circulation_context']
    skip='model_capability_has_no_openings' if category=='none' else 'entry_only_output_has_no_internal_opening_information' if context['opening_scope']=='entry_only' else None
    cfg=configuration(config) if not skip else deepcopy(config or {})
    result=dict(schema='d5_objective/1.0',dimension_key='circulation_accessibility',display_index=5,
                protocol_version=VERSION,packet_id=packet['packet_id'],matching_id=packet['matching_id'],
                case_id=packet['case_id'],opening_category=category,opening_evidence=deepcopy(packet['opening_evidence']),
                implementation_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).resolve().parent.glob('*.py'))},
                config=cfg,config_id=digest(cfg),function_version=FUNCTION_VERSION,
                scale_quality=packet['scale_quality'],spatial_validity=deepcopy(packet['spatial_validity']),
                dwelling_integrity=deepcopy(packet['dwelling_integrity']),
                dimension_gate=deepcopy(packet['dwelling_integrity']['quality_gate']),
                entry_result=dict(status='unknown',reason='not_executed',all_unusable=False),
                criteria={},navigation_evidence={},outstanding_inputs=[],publication_eligible=False)
    if skip:
        result.update(status='not_applicable',applicability=dict(applicable=False,reason=skip))
        result['criteria']={key:dict(status='not_applicable',score=None,reason=skip) for key in ['O1','O2']}
    else:
        result['applicability']=dict(applicable=True,reason='declared_door_capability')
        functions=classify(packet['units']);result['functions']={k:sorted(v) for k,v in functions.items()}
        quality=packet['scale_quality']
        scale_ok=quality in {'verified','dimension_calibrated'} or cfg['allow_development_scale'] and quality in {'estimated','convention'}
        if result['dimension_gate']['triggered']:
            reason=result['dimension_gate']['reason']
            rows=[dict(unit_id=u['id'],status='fail',score=0.,reason=reason,targets=[],paths=[]) for u in packet['units'] if u['applicable'] and functions[u['id']]&DESTINATIONS]
            tasks=[dict(t,status='fail',score=0.,reason=reason,candidates=[]) for t in make_tasks(packet['units'],functions)]
            result['criteria']=dict(O1=dict(status='complete',score=0.,units=rows,numerator=0,denominator=len(rows),reason=reason),O2=dict(status='complete',score=0.,tasks=tasks,numerator=0,denominator=len(tasks),reason=reason))
            result.update(status='objective_complete',entry_result=dict(status='not_evaluated',reason=reason,all_unusable=True))
        elif not scale_ok:
            reason='reliable_physical_scale_required_or_explicit_development_permission'
            result.update(status='scoring_precondition_failed')
            result['criteria']={key:dict(status='scoring_precondition_failed',score=None,reason=reason) for key in ['O1','O2']}
            result['outstanding_inputs']=[dict(field='scale_quality',value=quality,reason=reason)]
        else:
            assessed=analysis_packet(packet)
            scene=CirculationScene(assessed,cfg)
            queries=PathQueries(scene,cfg['max_path_queries'])
            o1,physical=space_reachability(assessed,scene,queries,functions)
            o2=life_tasks(assessed,scene,queries,functions,physical,cfg)
            result['criteria']=dict(O1=o1,O2=o2)
            result['entry_result']=deepcopy(scene.entry_result)
            result['entry_result']['all_unusable']=scene.entry_result['status']=='fail'
            result['navigation_evidence']=deepcopy(scene.evidence)
            result['path_query_count']=queries.count
            result['status']='objective_complete' if all(r['status'] in {'complete','not_applicable'} for r in [o1,o2]) else 'evaluation_error' if any(r['status']=='evaluation_error' for r in [o1,o2]) else 'scoring_precondition_failed'
            result['outstanding_inputs']=[dict(criterion=key,status=metric['status'],reason='unresolved_required_judgments',ids=metric.get('unknown_ids',[])) for key,metric in result['criteria'].items() if metric['status'] in {'scoring_precondition_failed','evaluation_error'}]
            result['publication_eligible']=quality in {'verified','dimension_calibrated'} and cfg['release_status']=='reviewed' and result['status']=='objective_complete'
            result['scale_notice']='development_only_source_scale_not_independently_measured' if quality in {'estimated','convention'} else 'source_scale_verified_or_dimension_calibrated'
    result['evidence']=_evidence(packet,result)
    result['objective_id']=digest(result)
    return result


def objective(packet, output, config=None):
    output=Path(output).resolve()
    require(not output.is_relative_to(Path(__file__).resolve().parent),'Output directory must be outside the D5 source directory')
    require(not output.exists() or not any(output.iterdir()),'D5 results must be written to a new empty directory')
    result=evaluate(packet,config)
    write_once(output/'d5_objective.json',result)
    from .evidence import write_evidence
    write_evidence(packet,result,output)
    write_once(output/'d5_result.json',summarize(result))
    return result


def summarize(obj, subjective=None, *, include_subjective=False):
    from plangrader.objective_summary import summarize_objective
    require(isinstance(obj.get('dimension_gate'),dict) and obj['dimension_gate']==obj.get('dwelling_integrity',{}).get('quality_gate'),'Missing or inconsistent frozen quality gate')
    require(obj.get('schema')=='d5_objective/1.0' and obj.get('objective_id')==digest({k:v for k,v in obj.items() if k!='objective_id'}),'Invalid D5 objective result digest')
    require(obj.get('config_id')==digest(obj['config']),'Invalid D5 configuration digest')
    for key in ['O1','O2']:
        metric=obj['criteria'][key];score=metric['score']
        require(score is None or isinstance(score,(float,int)) and not isinstance(score,bool) and math.isfinite(score) and 0<=score<=1,'D5 objective score must be in [0, 1] or null')
        require((metric['status']=='complete')==(score is not None),'D5 objective score is inconsistent with completion status')
    base=dict(dimension_key='circulation_accessibility',display_index=5,protocol_version=obj['protocol_version'],
              packet_id=obj['packet_id'],objective_id=obj['objective_id'],matching_id=obj['matching_id'],
              dimension_gate=deepcopy(obj['dimension_gate']),dwelling_integrity=deepcopy(obj.get('dwelling_integrity',{})))
    for key in ['opening_category','config_id','environment_model_id']:
        if key in obj:base[key]=obj[key]
    values=[obj['criteria'][k]['score'] for k in ['O1','O2']]
    base['objective_mean_01']=math.fsum(values)/2 if all(v is not None for v in values) else None
    if include_subjective or subjective is not None:
        from subjective_evaluation.summary import summarize_with_subjective
        return summarize_with_subjective(obj,base,subjective,'D5')
    return summarize_objective(obj,base,'D5')
