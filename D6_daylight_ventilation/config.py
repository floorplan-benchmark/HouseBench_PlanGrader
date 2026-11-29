"""D6 v4 configuration: O1 window-to-floor ratio and O2 ventilation aperture provision sharing a common reference window profile (no physical DF simulation)."""
from copy import deepcopy
from preprocessing.geometry_rules import require,finite
from .room_rules import WINDOW_RATIO,WINDOW_RATIO_SCOPE,VENTILATION_RATIOS,VERSION as FUNCTION_RULE

VERSION='D6/4.3-verified-contact-allocation'
DEFAULTS=dict(schema='d6_config/4.1',release_status='development',allow_development_scale=False,
    geometry_tolerance_m=1e-6,
    environment=dict(boundary_mode='independent_exposed_unit',north_angle_deg=0.),
    construction=dict(room_height_m=2.8,window_sill_m=.9,window_head_m=2.4,door_height_m=2.1,
        glass_visible_transmittance=.6,ceiling_reflectance=.8,wall_reflectance=.5,floor_reflectance=.2,
        ground_reflectance=.2,
        balcony_mode='enclosed_reference',
        door_glazing_policy='balcony_glass_other_opaque/1.0',
        window_geometry_policy='source_vertical_else_shared_reference',
        reference_window_profile='ideal_fully_openable_rectangle/1.0',
        reference_window_basis='controlled_reference_window_profile'),
    window_ratio=dict(method='window_floor_area_ratio',minimum_ratio=WINDOW_RATIO,excluded_below_m=.5,
        scope=sorted(WINDOW_RATIO_SCOPE),score_rule='shared_optical_area_proxy_capped_mean/1.0',
        basis='GB55015-2021_3.1.18_bedroom_study_living_1_7;kitchen_1_7_benchmark_reference;GB50096-2011_7.1.7_area_below_0.50m_excluded'),
    ventilation=dict(method='opening_area_requirement_ratio',indoor_doors='open',entry_door='closed',
        unknown_window_policy='shared_reference_fully_openable',bedroom_living_ratio=.05,kitchen_ratio=.10,
        kitchen_minimum_m2=.60,scope=FUNCTION_RULE,function_ratios=VENTILATION_RATIOS.copy(),balcony_rule='optional_path_shared_area_budget/1.0'))



def configuration(value=None):
    require(value is None or isinstance(value,dict),'D6 configuration must be a mapping object')
    value=value or {};require(value.get('schema','d6_config/4.1')=='d6_config/4.1','Legacy D6 configuration schema is not supported by the shared-aperture version')
    require(set(value)<=set(DEFAULTS)|{'review_record','reference_basis'},'D6 configuration contains undeclared fields')
    result=deepcopy(DEFAULTS)
    for key,item in value.items():
        if key in {'environment','construction','window_ratio','ventilation'}:
            require(isinstance(item,dict) and set(item)<=set(DEFAULTS[key]),f'{key} contains legacy or unknown parameters')
            result[key].update(deepcopy(item))
        else:result[key]=deepcopy(item)
    require(result['release_status'] in {'development','reviewed'} and type(result['allow_development_scale']) is bool,'Invalid release_status or allow_development_scale setting')
    require(finite(result['geometry_tolerance_m']) and 0<result['geometry_tolerance_m']<.001,'geometry_tolerance_m out of valid range and cannot act as geometry repair')
    c=result['construction'];w=result['window_ratio'];v=result['ventilation'];e=result['environment']
    require(e['boundary_mode'] in {'independent_exposed_unit','provided'},'Invalid exterior boundary_mode policy')
    require(finite(e['north_angle_deg']),'north_angle_deg must be finite')
    for key in ['room_height_m','door_height_m','window_head_m']:
        require(finite(c[key]) and c[key]>0,'Reference vertical heights must be positive finite numbers')
    require(finite(c['window_sill_m']) and 0<=c['window_sill_m']<c['window_head_m']<=c['room_height_m'],'Invalid reference window vertical span')
    require(c['door_height_m']<=c['room_height_m'],'door_height_m exceeds reference room_height_m')
    for key in ['glass_visible_transmittance','ceiling_reflectance','wall_reflectance','floor_reflectance','ground_reflectance']:
        require(finite(c[key]) and 0<=c[key]<=1,'Reference optical parameter must be in [0, 1]')
    require(c['glass_visible_transmittance']<=.918,'Thin-glass model requires glass_visible_transmittance <= 0.918')
    require(c['balcony_mode']=='enclosed_reference','Unlabelled balconies must use the enclosed_reference policy')
    require(c['door_glazing_policy']=='balcony_glass_other_opaque/1.0','Door glazing must use the uniform balcony-glass / other-opaque reference policy')
    require(w==DEFAULTS['window_ratio'],'Window-to-floor ratio scope, threshold, and 0.5 m cutoff are fixed and cannot be overridden per case')
    require(v==DEFAULTS['ventilation'],'Reference ventilation ratios and target scope are fixed and cannot be overridden per case')
    for key in ['window_geometry_policy','reference_window_profile']:
        require(c[key]==DEFAULTS['construction'][key],'O1 and O2 must share the same reference window geometry and operability policy')
    require(bool(c['reference_window_basis']),'reference_window_basis must be recorded and must not claim measured properties')
    if result['release_status']=='reviewed':
        require(result.get('review_record') and not result['allow_development_scale'],'Reviewed release requires review_record and verified physical scale')
    return result
