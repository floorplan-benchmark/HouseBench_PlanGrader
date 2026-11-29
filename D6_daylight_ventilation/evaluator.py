"""D6 objective evaluation and summarization: O1 window-to-floor area ratio and O2 exterior aperture provision, with centralized capability gating, frozen environment construction, and missing-input boundaries."""
from copy import deepcopy
from pathlib import Path
import hashlib
import math
import platform
import sys
from importlib.metadata import version

from preprocessing.environment_units import validate
from preprocessing.frozen import digest
from preprocessing.geometry_rules import require,finite
from preprocessing.storage import write_once
from .config import configuration,VERSION
from .geometry import build_model


def _source_hashes():
    return {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob('*.py'))}


IMPLEMENTATION_SHA256=_source_hashes()


def _assert_source_unchanged():
    require(_source_hashes()==IMPLEMENTATION_SHA256,'D6 source files changed during process execution; rerun in a fresh process and empty output directory',code='evaluation_error')


def _confirmed_metric_zero(model,key):
    field='score_daylight' if key=='O1' else 'score_ventilation'
    units=[u for u in model['units'] if u.get(field)]
    return model.get('dwelling_integrity',{}).get('whole_dwelling_failed') or model.get('empty_layout') or bool(units) and all(u['status']=='invalid' or u.get('layout_eligible') is False for u in units)


def objective(packet,output,config=None):
    _assert_source_unchanged()
    validate(packet)
    output=Path(output).resolve()
    require(not output.is_relative_to(Path(__file__).resolve().parent),'D6 output directory must be outside the implementation directory')
    require(not output.exists() or not any(output.iterdir()),'D6 output must be written to a new empty directory')
    cfg=configuration(config)
    base=dict(schema='d6_objective/4.1',dimension_key='daylight_ventilation',display_index=6,
              protocol_version=VERSION,case_id=packet['case_id'],packet_id=packet['packet_id'],
              matching_id=packet['matching_id'],config=cfg,config_id=digest(cfg),
              dwelling_integrity=deepcopy(packet['dwelling_integrity']),
              dimension_gate=deepcopy(packet['dwelling_integrity']['quality_gate']),
              opening_category=packet['opening_category'],scale_quality=packet['scale_quality'],
              implementation_sha256=deepcopy(IMPLEMENTATION_SHA256),
              runtime=dict(python=sys.version.split()[0],platform=platform.system(),
                           packages={name:version(name) for name in ['numpy','scipy','shapely','matplotlib']}),
              criteria={},environment_model_id=None,publication_eligible=False,outstanding_inputs=[])
    write_once(output/'configuration.json',cfg)
    if packet['opening_category']!='doors_windows':
        base.update(status='not_applicable',reason='requires_declared_door_and_window_output_capability')
        base['criteria']={k:dict(status='not_applicable',score=None,reason=base['reason'],unit_results=[]) for k in ['O1','O2']}
        model=None
    else:
        model=build_model(packet,cfg)
        base['environment_model_id']=model['model_id']
        write_once(output/'geometry_model.json',model)
        quality=packet['scale_quality']
        scale_allowed=quality in {'verified','dimension_calibrated'} or cfg['allow_development_scale'] and quality in {'estimated','convention'}
        for key in ['O2','O1']:
            field='score_daylight' if key=='O1' else 'score_ventilation'
            eligible=[u for u in model['units'] if u.get(field)]
            if base['dimension_gate']['triggered']:
                metric=dict(status='complete',score=0.,physical_status='not_executed_dimension_gate',reason=base['dimension_gate']['reason'],
                            unit_results=[dict(unit_id=u['id'],status='skipped_by_dimension_gate',score=0.,source_spatial_status=u['status'],reason=base['dimension_gate']['reason']) for u in eligible])
            elif not eligible and not model.get('empty_layout'):
                metric=dict(status='not_applicable',score=None,reason='no_eligible_units',unit_results=[])
            elif not scale_allowed and not _confirmed_metric_zero(model,key):
                rows=[dict(unit_id=u['id'],status='confirmed_failure' if u['status']=='invalid' else 'unknown',score=0. if u['status']=='invalid' else None) for u in eligible]
                metric=dict(status='scoring_precondition_failed',score=None,reason='reliable_scale_required_or_explicit_development_profile',unit_results=rows)
            elif model.get('no_exterior_supply_certificate'):
                certificate=model['no_exterior_supply_certificate']
                metric=dict(status='complete',score=0.,physical_status='analytically_proven_zero_supply',
                    reason='no_exterior_supply_zero_lower_and_upper_bounds',
                    certificate=deepcopy(certificate),
                    unit_results=[dict(unit_id=u['id'],status='complete',score=0.,
                        available_external_supply=0.,reason='no_exterior_supply_zero_lower_and_upper_bounds') for u in eligible],
                    preserved_internal_geometry_uncertainty=certificate['preserved_internal_unknown_ids'])
            elif key=='O1':
                from .window_ratio import evaluate
                metric=evaluate(model,cfg)
            else:
                from .ventilation import evaluate
                metric=evaluate(model,cfg,output/'ventilation')
            metric['aperture_geometry_id']=model['aperture_geometry_id']
            _assert_source_unchanged()
            require(metric.get('status') in {'complete','not_applicable','scoring_precondition_failed','evaluation_error','score_rule_pending'},'Evaluation engine returned an unknown status',code='evaluation_error')
            score=metric.get('score')
            require((metric['status']=='complete' and finite(score) and 0<=score<=1) or (metric['status']!='complete' and score is None),'Engine score is inconsistent with completion status',code='evaluation_error')
            base['criteria'][key]=metric
        base['criteria']={k:base['criteria'][k] for k in ['O1','O2']}
        statuses=[m['status'] for m in base['criteria'].values()]
        base['status']='objective_complete' if all(s in {'complete','not_applicable'} for s in statuses) else 'evaluation_error' if 'evaluation_error' in statuses else 'scoring_precondition_failed' if 'scoring_precondition_failed' in statuses else 'score_rule_pending'
        base['outstanding_inputs']=[dict(criterion=k,status=m['status'],reason=m.get('reason'),issues=m.get('issues',[])) for k,m in base['criteria'].items() if m['status'] not in {'complete','not_applicable'}]
        base['publication_eligible']=cfg['release_status']=='reviewed' and quality in {'verified','dimension_calibrated'} and all(s=='complete' for s in statuses)
        base['reference_notice']='Serial/shared optical aperture-area proxy (GB55015-2021 3.1.18 reference; kitchen 1/7 benchmark reference) and ventilation-area ratios; shared geometry, no illuminance, regulatory compliance, or airflow claim.'
    base['artifact_sha256']={p.relative_to(output).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(output.rglob('*')) if p.is_file()}
    base['objective_id']=digest(base)
    write_once(output/'d6_objective.json',base)
    write_once(output/'d6_result.json',summarize(base))
    from .evidence import write_evidence
    write_evidence(packet,base,model,output)
    return base


def summarize(obj, subjective=None, *, include_subjective=False):
    from plangrader.objective_summary import summarize_objective
    require(isinstance(obj.get('dimension_gate'),dict) and obj['dimension_gate']==obj.get('dwelling_integrity',{}).get('quality_gate'),'Missing or inconsistent frozen quality gate')
    require(obj.get('schema')=='d6_objective/4.1' and obj.get('objective_id')==digest({k:v for k,v in obj.items() if k!='objective_id'}),'D6 objective result was modified or comes from an incompatible schema')
    require(obj['config_id']==digest(obj['config']),'Invalid D6 unified environment configuration digest')
    base=dict(dimension_key='daylight_ventilation',display_index=6,protocol_version=obj['protocol_version'],
              packet_id=obj['packet_id'],objective_id=obj['objective_id'],matching_id=obj['matching_id'],
              dimension_gate=deepcopy(obj['dimension_gate']),dwelling_integrity=deepcopy(obj.get('dwelling_integrity',{})))
    for key in ['opening_category','config_id','environment_model_id']:
        if key in obj:base[key]=obj[key]
    values=[obj['criteria'][k]['score'] for k in ['O1','O2']]
    base['objective_mean_01']=math.fsum(values)/2 if all(v is not None for v in values) else None
    if include_subjective or subjective is not None:
        from subjective_evaluation.summary import summarize_with_subjective
        return summarize_with_subjective(obj,base,subjective,'D6')
    return summarize_objective(obj,base,'D6')
