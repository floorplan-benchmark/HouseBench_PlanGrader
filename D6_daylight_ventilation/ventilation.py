"""O2: reference openable aperture area provision ratio by room function; does not estimate airflow or mechanical exhaust."""
from pathlib import Path
import json
from .apertures import area,interfaces,ventilating,net_area
from .room_rules import reference_details,VERSION as FUNCTION_RULE
from .connection_diagnostics import diagnostics
from preprocessing.frozen import digest

VERSION='opening_area_requirement_ratio/2.0'


def requirement(unit,A,cfg):
    functions=set(unit['functions'])
    if 'Kitchen' in functions:
        if functions-{'Kitchen'}:return None,None,'composite_kitchen_area_not_separately_identified'
        return max(cfg['kitchen_ratio']*A,cfg['kitchen_minimum_m2']),cfg['kitchen_ratio'],None
    rates=[cfg['function_ratios'][f] for f in functions if f in cfg['function_ratios']]
    if not rates:return None,None,'no_frozen_ventilation_function_reference'
    return max(rates)*A,max(rates),None


def uncertain_for(model,unit):
    issues=[i['code'] for i in model.get('issues',[]) if 'O2' in i.get('blocking_for',[]) and i['code'] in
            {'unknown_fixed_obstacles','boundary_configuration_mismatch','incomplete_export_geometry','thick_wall_aperture_reconstruction_missing'}]
    balconies={s for u in model['units'] if u['functions']==['Balcony'] for s in u.get('source_room_ids',[u['id']])}
    for o in model['openings']:
        if 'O2' in o.get('ignored_for',[]) or o.get('role')=='entry' or o.get('operability')=='fixed' or o.get('invalid_host_unit_ids'):continue
        if o['status']!='unknown' and not o.get('optical_extent_unknown'):continue
        declared=set(o.get('declared_room_ids',[]))
        if o['kind']=='door' and declared and not declared&balconies:continue
        if not declared or declared&set(unit.get('source_room_ids',[unit['id']])):issues.append('opening:'+o['id'])
    return sorted(set(issues))


def evaluate(model,config,output_dir=None):
    if config.get('schema')!='d6_config/4.1' or config['ventilation']['method']!='opening_area_requirement_ratio':
        raise ValueError('O2 requires d6_config/4.1 with opening_area_requirement_ratio; legacy topology configs cannot be mixed')
    cfg=config['ventilation'];diag=diagnostics(model);units={u['id']:u for u in model['units']}
    eligible=[u for u in model['units'] if u.get('score_ventilation')];records={};groups={}
    for u in eligible:
        uid=u['id'];A=net_area(model,uid)
        failed=u['status']=='invalid' or u.get('layout_eligible') is False
        r=dict(unit_id=uid,status='confirmed_failure' if failed else 'complete',score=0. if failed else None,
               functions=u['functions'],reference_details=reference_details(u['functions']),
               assessment_scope='natural_opening_potential_only;mechanical_ventilation_not_assessed',
               room_area_m2=A,room_required_area_m2=None,available_room_opening_area_m2=None,
               direct_external_opening_ids=[],balcony_checks=[],missing_inputs=[],reason=u.get('invalid_reason') if failed else None)
        records[uid]=r
        if failed:continue
        if u['status']=='unknown' or A<=0:r.update(status='unknown',missing_inputs=['valid_net_room_area']);continue
        need,rate,problem=requirement(u,A,cfg)
        if problem:r.update(status='unknown',missing_inputs=[problem]);continue
        direct,balconies=interfaces(model,uid,ventilating);used=direct+[o for v in balconies.values() for o in v]
        try:available=area(used,True)
        except ValueError as exc:r.update(status='unknown',missing_inputs=[str(exc)]);continue
        r.update(room_required_area_m2=need,requirement_ratio=rate,available_room_opening_area_m2=available,
                 direct_available_area_m2=area(direct,True),
                 direct_external_opening_ids=[o['id'] for o in direct],room_opening_ids=sorted({o['id'] for o in used}),
                 room_opening_height_m={o['id']:o['head_m']-o['sill_m'] for o in used},
                 provision_ratio=min(available/need,1.),missing_inputs=uncertain_for(model,u))
        component_checks=[]
        from shapely.geometry import shape
        for zone in [z for z in model['zones'] if z['unit_id']==uid]:
            d,bs=interfaces(model,uid,ventilating,[zone['id']]);supply=area(d+[o for v in bs.values() for o in v],True)
            component_checks.append(dict(zone_id=zone['id'],available_area_m2=supply,required_area_m2=rate*shape(zone['geometry']).area,
                                        ratio=min(1.,supply/(rate*shape(zone['geometry']).area))))
        r['component_supply_checks']=component_checks
        for bid,inner in balconies.items():groups.setdefault(bid,[]).append(uid)
    # Balcony records summarize raw supply and combined floor area for diagnostics only; room scores are determined by the shared allocation LP.
    balcony_results={}
    for bid,parents in groups.items():
        b=units[bid];B=net_area(model,bid);outer,_=interfaces(model,bid,ventilating)
        available=b.get('attributes',{}).get('external_openable_area_m2') if b.get('balcony_mode')=='open' else area(outer,True)
        direct_rows=[o for p in parents for o in interfaces(model,p,ventilating)[0]]
        direct_area=area(direct_rows,True);rates={records[p]['requirement_ratio'] for p in parents}
        required=max(next(iter(rates))*(sum(records[p]['room_area_m2'] for p in parents)+B),sum(records[p]['room_required_area_m2'] for p in parents)) if len(rates)==1 else None
        balcony_results[bid]=dict(balcony_id=bid,served_unit_ids=sorted(parents),balcony_area_m2=B,
            available_area_m2=available,required_area_m2=required,served_rooms_direct_area_m2=direct_area,
            combined_external_area_m2=available+direct_area if available is not None else None,
            external_opening_ids=[o['id'] for o in outer],missing_inputs=uncertain_for(model,b),
            interpretation='diagnostic_only; optional paths share physical capacity in allocation LP')
        for uid in parents:records[uid]['missing_inputs']+=balcony_results[bid]['missing_inputs']
    from .opening_allocation import allocate,AllocationError
    allocation={};allocation_error=None
    try:allocation=allocate(model,records)
    except AllocationError as exc:allocation_error=str(exc)
    except ValueError as exc:
        for r in records.values():
            if r['status']!='confirmed_failure':r['missing_inputs'].append(str(exc))
    rows=[]
    for uid,r in records.items():
        if r['status']!='confirmed_failure':
            r['balcony_checks']=[b for b in balcony_results.values() if uid in b['served_unit_ids']]
            if allocation_error:r.update(status='evaluation_error',score=None,reason=allocation_error)
            elif r['missing_inputs'] or uid not in allocation.get('scores',{}):
                r.update(status='unknown',score=None,reason='required_opening_or_reference_data_missing')
            else:
                value=allocation['scores'][uid]
                r.update(score=value,allocated_opening_area_m2=value*r['room_required_area_m2'],
                         reason=None if value>=1-1e-9 else 'shared_opening_supply_below_reference')
        r['components']=next((v['components'] for v in diag['unit_results'] if v['unit_id']==uid),[])
        rows.append(r)
    if model.get('empty_layout'):status='complete';score=0.;reason='confirmed_empty_layout'
    elif not rows:status='not_applicable';score=None;reason='no_function_reference_targets'
    elif allocation_error:status='evaluation_error';score=None;reason=allocation_error
    elif any(r['score'] is None for r in rows):status='scoring_precondition_failed';score=None;reason='required_area_or_aperture_data_missing'
    else:status='complete';score=sum(r['score'] for r in rows)/len(rows);reason=None
    scenario=dict(indoor_doors='open',entry_door='closed',fixed_windows='closed',unknown_windows='reference_fully_openable',
                  airflow_model_used=False,window_geometry='same_resolved_apertures_as_O1')
    result=dict(allocation_certificate=allocation,metric='O2',implementation_version=VERSION,status=status,score=score,reason=reason,unit_results=rows,
        scope=FUNCTION_RULE,excluded_units=[dict(unit_id=u['id'],functions=u['functions'],reason='outside_explicit_reference_scope') for u in model['units'] if not u.get('score_ventilation')],
        scenario_id='AREA_'+digest(scenario)[:16],scenario=scenario,network=diag['network'],connection_diagnostics=diag['unit_results'],
        balcony_groups=list(balcony_results.values()),reference='per_function_reference_details;standard_and_benchmark_analogies_distinguished',
        limitations=['capped area-to-requirement ratio is a benchmark score, not airflow fraction or full code compliance',
                     'reference window dimensions/openability are not actual measured sash properties',
                     'indirect routes through other occupied rooms do not substitute required direct openings'])
    if output_dir:
        out=Path(output_dir);out.mkdir(parents=True,exist_ok=True);(out/'ventilation.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result
