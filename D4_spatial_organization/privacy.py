"""D4-O3 bedroom visual privacy for door-capable layouts with continuous-geometry entry connectivity verification."""
from copy import deepcopy
import math
from shapely.ops import unary_union
from shapely.errors import GEOSException
from preprocessing.geometry_rules import require
from preprocessing.opening_topology import build as topology
from .semantics import PUBLIC
from .exposure import Visibility,integrate

DEFAULT=dict(schema='d4_exposure_config/1.0',initial_sample_exponent=7,max_sample_exponent=12,
             integration_tolerance=.005,sampling_seed=20261028,release_status='development',
             basis='area_weighted_actual_private_exposure;fixed_nested_Sobol;no_candidate_doors_or_visibility_rank')


def configuration(config=None):
    cfg=deepcopy(DEFAULT if config is None else config)
    require(set(cfg)==set(DEFAULT) and cfg['schema']==DEFAULT['schema'],'Expected complete d4_exposure_config/1.0 configuration')
    require(type(cfg['initial_sample_exponent']) is int and type(cfg['max_sample_exponent']) is int
            and 4<=cfg['initial_sample_exponent']<=cfg['max_sample_exponent']-2<=14,'Invalid integration sample exponent budget')
    require(type(cfg['integration_tolerance']) in {int,float} and math.isfinite(cfg['integration_tolerance'])
            and 0<cfg['integration_tolerance']<=.02,'Invalid area integration tolerance')
    require(type(cfg['sampling_seed']) is int and cfg['sampling_seed']>=0,'Invalid numerical integration sampling seed')
    require(cfg['release_status']=='development' and cfg['basis'],'Invalid exposure configuration release_status or basis')
    return cfg


def applicability(packet):
    category=packet.get('opening_category')
    require(category in {'none','doors','doors_windows'},'D4-O3 requires an explicit opening_category capability field',code='scoring_precondition_failed')
    return category!='none'


def not_applicable(cfg):
    return dict(status='not_applicable',score=None,mode='no_generated_openings',config=cfg,
                reason='model_capability_has_no_openings',denominator=0,rooms=[])


def evaluate(packet,functions,config=None):
    cfg=configuration(config)
    if not applicability(packet):return not_applicable(cfg)
    bedrooms=[u for u in packet['units'] if u['applicable'] and 'bedroom' in functions[u['id']]]
    base=dict(config=cfg,mode='observed_private_area_exposure',denominator=len(bedrooms),
        definition='one_minus_public_area_mean_visible_bedroom_area_fraction',
        observation_scenario='actual_interior_door_apertures_open;no_added_openings',
        comparison_scope='door_capable_layouts_only')
    if not bedrooms:return dict(base,status='not_applicable',score=None,reason='no_sleeping_units',rooms=[])
    if any(functions[u['id']]&PUBLIC for u in bedrooms):
        return dict(base,status='scoring_precondition_failed',score=None,reason='mixed_sleeping_public_unit_without_distinct_observation_regions')
    states=packet['spatial_validity']['units'];vc=packet.get('visual_context') or {}
    def zero(reason):return dict(base,status='complete',score=0.,reason=reason,rooms=[dict(unit_id=u['id'],score=0.,reason=reason) for u in bedrooms],
                                unused_opening_ids=[o['id'] for o in vc.get('openings',[])])
    if all(states[u['id']]['status']!='valid' for u in bedrooms):return zero('all_sleeping_units_invalid')
    if not any(functions[u['id']]&PUBLIC for u in packet['units'] if u['applicable']):
        return dict(base,status='not_applicable',score=None,reason='no_shared_living_reference')
    if not any(functions[u['id']]&PUBLIC and states[u['id']]['status']=='valid' for u in packet['units'] if u['applicable']):
        return zero('all_public_reference_units_invalid')
    try:
        require(vc.get('opening_information')=='complete','Opening information is incomplete for a door-capable layout',code='scoring_precondition_failed')
        if vc.get('entry',{}).get('status')=='missing':return zero('confirmed_missing_actual_entry')
        model=topology(packet);base['opening_topology']=model['evidence']
        if model['evidence']['entry_status']!='connected':return zero_with_evidence(base,bedrooms,'actual_entry_not_on_valid_interface')
        engine=Visibility(model['floor'],model['barriers']);rows={};tasks={};publics={}
        for u in bedrooms:
            uid=u['id']
            if uid not in model['rooms']:
                rows[uid]=dict(unit_id=uid,score=0.,reason='invalid_or_conflicting_room');continue
            state=model['evidence']['room_connectivity'][uid]
            if not state['connected_to_entry']:
                rows[uid]=dict(unit_id=uid,score=0.,reason='room_not_fully_connected_to_actual_entry',unconnected_area_m2=state['unconnected_area_m2']);continue
            components=tuple(state['components'])
            domain=unary_union([model['components'][i] for i in components])
            public=unary_union([p.intersection(domain) for rid,p in model['rooms'].items() if functions[rid]&PUBLIC])
            if public.is_empty or public.area<=1e-10:
                rows[uid]=dict(unit_id=uid,score=0.,reason='no_public_reference_in_entry_connected_component');continue
            publics[components]=public;tasks.setdefault(components,{})[uid]=model['rooms'][uid]
        evidence=[]
        for components,rooms in tasks.items():
            result=integrate(publics[components],rooms,engine,cfg);result['continuous_components']=list(components);evidence.append(result)
            for uid,value in result['exposure'].items():
                rows[uid]=dict(unit_id=uid,score=max(0.,min(1.,1-value)),mean_visible_area_fraction=value,
                              public_area_m2=publics[components].area,bedroom_area_m2=rooms[uid].area,
                              observer_count=result['sample_count'],reason=None)
        ordered=[rows[u['id']] for u in bedrooms]
        return dict(base,status='complete',score=math.fsum(r['score'] for r in ordered)/len(ordered),rooms=ordered,
                    integration=evidence,reason=None,limitations=['geometric_direct_visual_exposure_under_open_door_scenario',
                        'does_not_measure_acoustics_furniture_or_human_clearance','numerical_integration_not_external_architect_validation'])
    except (ValueError,RuntimeError,GEOSException) as exc:
        code=getattr(exc,'code','evaluation_error')
        return dict(base,status='scoring_precondition_failed' if code in {'invalid_input','scoring_precondition_failed'} else 'evaluation_error',
                    score=None,reason=str(exc))


def zero_with_evidence(base,bedrooms,reason):
    return dict(base,status='complete',score=0.,reason=reason,rooms=[dict(unit_id=u['id'],score=0.,reason=reason) for u in bedrooms])
