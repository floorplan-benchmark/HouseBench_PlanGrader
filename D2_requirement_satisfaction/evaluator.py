"""D2 requirement satisfaction evaluator using frozen preprocessing matches without re-running the matching solver."""
from collections import Counter
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shapely.errors import GEOSException
from preprocessing.features import RoomContext
from preprocessing.contracts import adjacency_modes
from D2_requirement_satisfaction.connections import observed_connections, connection_score
from preprocessing.frozen import validate_frozen
from preprocessing.geometry_rules import EvaluationError, require, geometry, iou, entrance_iou
from preprocessing.spatial_validity import check

PROTOCOL='2.5'


def validity_constrained_adjacency(context,gen,links,spatial_context,validity_config):
    """Apply shared spatial validity preconditions to frozen matches without re-selecting pairs or altering the required-edge denominator."""
    units=[dict(id=j,geometry=room['geometry'],applicable=True) for j,room in context.generated.items()]
    report=check(units,gen['coordinates'],spatial_context if spatial_context is not None else gen.get('spatial_context'),validity_config)
    # Shares spatial validity conflict facts across dimensions, but D2 O5 does not propagate self-intersecting room encroachments as failures of valid rooms.
    invalid_ids={uid for uid,r in report['units'].items() if r['invalid_reason']}
    active_conflict_ids={uid for p in report['pairs'] if p['status']=='conflict' and not invalid_ids.intersection(p['room_ids']) for uid in p['room_ids']}
    pair_rows={tuple(p['room_ids']):p for p in report['pairs']}
    unknown_active_pairs={p['id'] for p in report['pairs'] if p['status']=='unknown' and not invalid_ids.intersection(p['room_ids'])}
    terms=[];eligible=set()
    for a,b in sorted(context.edges):
        j,k=links[a],links[b];value=None;reason=None
        if j is None or k is None:value=0.;reason='unmatched_required_room'
        else:
            states=[report['units'][j],report['units'][k]]
            pair=pair_rows[tuple(sorted((j,k)))]
            if {j,k}&invalid_ids:value=0.;reason='invalid_room_endpoint'
            elif {j,k}&active_conflict_ids:value=0.;reason='conflict_between_valid_rooms'
            elif pair['status']=='not_comparable':value=0.;reason=pair['reason']
            elif any(s['uncertainties'] or unknown_active_pairs.intersection(s['unknown_pair_ids']) for s in states):
                require(False,f'O5 spatial validity check for rooms {j}/{k} lacks required preconditions: {[s["uncertainties"] for s in states]}',
                        code='scoring_precondition_failed',metric='O5')
            else:eligible.add(tuple(sorted((j,k))));reason='evaluate_adjacency'
        terms.append(dict(required_pair=[a,b],generated_pair=[j,k],score=value,reason=reason))
    blockers={pair:{k for k in context.generated if k not in pair and k not in invalid_ids
              and all(pair_rows[tuple(sorted((k,j)))]['status']!='not_comparable' for j in pair)} for pair in eligible}
    values=context.adjacency_values(gen,eligible,report['config']['area_tolerance'],blocker_ids_by_pair=blockers)
    modes = adjacency_modes(context.req, context.edges)
    typed_pairs = {tuple(sorted(t['generated_pair'])) for t in terms
                   if t['reason'] == 'evaluate_adjacency' and modes.get(tuple(t['required_pair']), 'spatial') != 'spatial'}
    observations, completeness = ({}, None)
    if typed_pairs:
        observations, completeness = observed_connections(gen, context.shapes, invalid_ids | active_conflict_ids, typed_pairs)
    for term in terms:
        mode = modes.get(tuple(term['required_pair']), 'spatial')
        term['required_relation'] = mode
        if term['reason'] != 'evaluate_adjacency':
            continue
        pair = tuple(sorted(term['generated_pair']))
        spatial = bool(values[pair])
        term['spatial_adjacency'] = spatial
        if mode == 'spatial':
            term['score'] = float(spatial)
            continue
        actual = observations[pair]
        term['opening_ids'] = actual
        term['opening_observation'] = completeness
        term['score'] = float(connection_score(mode, spatial, actual, completeness))
        term['reason'] = 'requested_connection_satisfied' if term['score'] else 'requested_connection_not_satisfied'
    score=None if any(t['score'] is None for t in terms) else math.fsum(t['score'] for t in terms)/len(terms)
    return score,dict(denominator=len(terms),score_semantics='validity_constrained_input_relation',terms=terms,spatial_validity=report,
        policy='invalid_endpoints_zero_only_valid_room_conflicts_propagate',
        excluded_invalid_room_ids=sorted(invalid_ids),zero_due_to_valid_room_conflict_ids=sorted(active_conflict_ids),
        ignored_invalid_occupancy_pair_ids=[p['id'] for p in report['pairs'] if p['status']=='conflict' and invalid_ids.intersection(p['room_ids'])])


def generated_feature(doc, name, kind, basis, metric):
    value=doc.get(name)
    require(isinstance(value,dict),f'Generated {name} was not exported; cannot infer it was ungenerated',code='needs_data',metric=metric)
    if value.get('status')=='missing':return geometry(None,kind,empty=True)
    require(value.get('status')=='present',f'Generated {name} extraction failed or has an unknown status',code='needs_data',metric=metric)
    require(value.get('basis')==basis,f'Geometric basis mismatch for {name}',code='needs_data',metric=metric)
    if name=='entrance':require(value.get('kind')==kind,'Entrance geometry kind mismatch; conversion rules must be fixed beforehand',code='needs_data',metric=metric)
    require(value.get('source') in {'network_prediction','native_postprocess','postprocessed_prediction','derived_from_generated_geometry'},
            f'{name} must declare a valid generation source and cannot copy requirement geometry directly',code='needs_data',metric=metric)
    # An explicitly submitted empty geometry represents an ungenerated feature; missing/null fields remain export errors.
    require(isinstance(value.get('geometry'),dict),f'Generated {name} is missing an explicit geometry object',metric=metric)
    return geometry(value['geometry'],kind,empty=True)


def calculate(req, gen, area_ranges=None, matching=None,spatial_context=None,validity_config=None):
    context=RoomContext(req,gen,area_ranges,build_adjacency=False)
    require(context.enabled, 'No applicable metrics; cannot compute D2 requirement satisfaction', code='no_applicable_metrics')
    if 'O5' in context.enabled:
        provenance = req.get('provenance', {})
        declared = set(provenance.get('actual_conditions', [])) | set(provenance.get('actual_input_keys', []))
        require(not declared.intersection({'door_connections','open_connections'}) or 'adjacency_conditions' in req,
                'Legacy requirements lack actual input connection types (adjacency_conditions); re-export requirements and refreeze matching', code='needs_data', metric='O5')
    bind_ctx = 'O5' in context.enabled
    links=validate_frozen(
        matching,
        req,
        gen,
        area_ranges,
        context,
        spatial_context=spatial_context if bind_ctx else None,
        validity_config=validity_config if bind_ctx else None,
        check_context_digests=bind_ctx,
    )
    scores=context.scores(links)
    validity=None
    if 'O5' in context.enabled:
        scores['O5'],validity=validity_constrained_adjacency(context,gen,links,spatial_context,validity_config)
    if 'O1' in context.enabled:
        actual=Counter(r['type'] for r in context.valid.values())
        requested=Counter(r['type'] for r in context.rooms.values())
        scores['O1']=2*sum(min(n,actual[t]) for t,n in requested.items())/(sum(requested.values())+sum(actual.values()))
    if 'O6' in context.enabled:
        outline,basis=context.outline
        scores['O6']=iou(outline,generated_feature(gen,'outline','area',basis,'O6'))
    if 'O7' in context.enabled:
        entry,kind,basis=context.entrance
        tolerance=req['entrance'].get('position_tolerance_m',0.05)
        scores['O7']=entrance_iou(entry,generated_feature(gen,'entrance',kind,basis,'O7'),kind,tolerance)
    scores={k:scores[k] for k in context.enabled}
    value=None if any(s is None for s in scores.values()) else math.fsum(scores.values())/len(context.enabled)
    result=dict(dimension='D2',dimension_key='requirement_satisfaction',display_index=2,protocol_version=PROTOCOL,matching_id=matching['matching_id'],
                matching_status=matching['solver']['primary_status'],
                metric_scores=scores,score_01=value,score_05=round(5*value,2) if value is not None else None)
    if validity is not None:result['O5_evidence']=validity
    require(value is not None,'One or more metrics remain undetermined; resolve preconditions before scoring',code='scoring_precondition_failed')
    return result


def evaluate(req, gen, area_ranges=None, matching=None,spatial_context=None,validity_config=None):
    try:return calculate(req,gen,area_ranges,matching,spatial_context,validity_config)
    except EvaluationError as exc:
        return dict(dimension='D2',dimension_key='requirement_satisfaction',display_index=2,protocol_version=PROTOCOL,status=exc.code,error=dict(metric=exc.metric,message=str(exc)))
    except (KeyError,TypeError,ValueError,AttributeError,OverflowError,GEOSException) as exc:
        return dict(dimension='D2',dimension_key='requirement_satisfaction',display_index=2,protocol_version=PROTOCOL,status='invalid_input',error=dict(metric=None,message=f'Invalid input structure: {exc}'))
