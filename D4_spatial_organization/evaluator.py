"""D4 spatial organization objective evaluation (O1 functional support, O2 public coherence, O3 visual privacy) and summarization."""
from copy import deepcopy
from pathlib import Path
import math
import hashlib
from preprocessing.frozen import digest
from preprocessing.geometry_rules import require
from preprocessing.storage import write_once
from preprocessing.organization_units import validate
from preprocessing.dwelling_integrity import analysis_packet
from .semantics import classify, VERSION as FUNCTION_VERSION
from .functional import support, coherence
from .privacy import evaluate as privacy, configuration, applicability, not_applicable

VERSION = 'D4/4.1-bedroom-public-organization'


def objective(packet, output, visual_config=None):
    validate(packet)
    output = Path(output).resolve()
    require(not output.is_relative_to(Path(__file__).resolve().parent), 'Cannot write results inside the D4 package directory')
    require(not output.exists() or not any(output.iterdir()), 'D4 output must be saved to a new empty directory')
    original_packet = packet
    packet = analysis_packet(packet)
    integrity = packet['dwelling_integrity']
    states = packet['spatial_validity']['units']
    unknown = [uid for uid, s in states.items() if s['status'] == 'unknown']
    require(not unknown, f'Spatial validity preconditions failed: {unknown}', code='scoring_precondition_failed')
    functions = classify(packet['units']); config = configuration(visual_config)
    gate = integrity['quality_gate']
    if gate['triggered']:
        criteria = {k: dict(status='complete', score=0., reason=gate['reason'], score_semantics='dimension_gate_zero') for k in ['O1', 'O2', 'O3']}
        criteria['O3']['mode'] = 'not_executed_dimension_gate'
        if not applicability(packet): criteria['O3'] = not_applicable(config)
    else:
        from .profiling import performance_log
        with performance_log(output/'execution_timing.jsonl'):
            criteria = dict(O1=support(packet, functions), O2=coherence(packet, functions), O3=privacy(packet, functions, config))
    result = dict(dimension_key='functional_organization', display_index=4, schema='d3_objective/1.0', protocol_version=VERSION, packet_id=packet['packet_id'],
                  matching_id=packet['matching_id'], function_version=FUNCTION_VERSION,
                  functions={k: sorted(v) for k, v in functions.items()}, config=config,
                  config_id=digest(config), dimension_gate=gate, dwelling_integrity=integrity,
                  spatial_validity=original_packet['spatial_validity'], criteria=criteria)
    source_files = [*Path(__file__).parent.glob('*.py'), Path(__file__).parent.parent/'preprocessing/opening_topology.py']
    result['implementation_sha256'] = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_files}
    if 'opening_category' in packet:
        result['opening_category'] = packet['opening_category']
        result['opening_evidence'] = packet['opening_evidence']
    result['objective_id'] = digest(result)
    write_once(output/'d3_objective.json', result)
    write_once(output/'d3_privacy_evidence.json', criteria['O3'])
    from .evidence import write_evidence
    write_evidence(packet, result, output)
    return result


def summarize(obj, subjective=None, *, include_subjective=False):
    from plangrader.objective_summary import summarize_objective
    require(isinstance(obj.get('dimension_gate'), dict) and obj['dimension_gate'] == obj.get('dwelling_integrity', {}).get('quality_gate'), 'Missing or inconsistent frozen quality gate in objective result')
    require(obj.get('schema') == 'd3_objective/1.0' and obj.get('objective_id') == digest({k: v for k, v in obj.items() if k != 'objective_id'}), 'D4 objective result digest mismatch or unsupported schema')
    base = dict(dimension_key='functional_organization', display_index=4, protocol_version=obj['protocol_version'],
                packet_id=obj['packet_id'], objective_id=obj['objective_id'], matching_id=obj['matching_id'],
                dimension_gate=deepcopy(obj['dimension_gate']), dwelling_integrity=deepcopy(obj.get('dwelling_integrity', {})))
    for key in ['opening_category', 'config_id', 'environment_model_id']:
        if key in obj: base[key] = obj[key]
    base.update(o3_mode=obj['criteria']['O3'].get('mode'), comparability_scope='same-objective-scope',
                o3_applicable=obj['criteria']['O3']['status'] != 'not_applicable')
    if include_subjective or subjective is not None:
        from subjective_evaluation.summary import summarize_with_subjective
        return summarize_with_subjective(obj, base, subjective, 'D4')
    return summarize_objective(obj, base, 'D4')
