"""Batch-fixed agent geometry and tolerance policy; effective agent radius must be explicitly configured."""
from copy import deepcopy
from preprocessing.geometry_rules import finite, require

VERSION='D5/1.13-certified-entry-and-clearance'
DEFAULTS=dict(schema='d5_config/1.0',geometry_tolerance_m=1e-6,buffer_quad_segs=32,
              max_navigation_nodes=30000,max_candidates_per_task=128,max_path_queries=20000,
              allow_development_scale=False,release_status='development',
              positive_clearance_proof='metric_decimal_lattice/1.0', explicit_unlabelled_transit='forbidden',
              unresolved_geometry_witness=True, unresolved_interface_distance_bound=True,
              contact_policy='positive_clearance',target_policy='all_positive_area_clearance_components',
              unknown_bathroom_role='shared_unless_declared_private',
              unknown_balcony_role='fixed_broad_compatibility',
              corridor_destination_policy='circulation_only_excluded_from_O1')


def configuration(value):
    require(isinstance(value,dict),'Explicit D5 configuration is required, including agent_radius_m',code='scoring_precondition_failed')
    result=deepcopy(DEFAULTS);result.update(value)
    require(result['schema']=='d5_config/1.0','Invalid D5 configuration schema version')
    require(finite(result.get('agent_radius_m')) and result['agent_radius_m']>0,'Positive finite agent_radius_m is required',code='scoring_precondition_failed')
    require(isinstance(result.get('agent_basis'),str) and result['agent_basis'].strip(),'agent_basis documentation string is required',code='scoring_precondition_failed')
    require(type(result['allow_development_scale']) is bool,'allow_development_scale must be a boolean')
    require(result['release_status'] in {'development','reviewed'},'Invalid configuration release_status')
    for key in ('unresolved_geometry_witness','unresolved_interface_distance_bound'):
        require(type(result[key]) is bool,f'{key} must be a boolean')
    require(result['contact_policy']=='positive_clearance','This version requires positive_clearance contact policy; critical boundary contact requires certification')
    for key in ['target_policy','unknown_bathroom_role','unknown_balcony_role','corridor_destination_policy']:
        require(result[key]==DEFAULTS[key],f'Fixed policy parameter cannot be overridden per case: {key}')
    for key in ['max_navigation_nodes','max_candidates_per_task','max_path_queries','buffer_quad_segs']:
        require(type(result[key]) is int and result[key]>0,f'Configuration parameter {key} must be a positive integer')
    require(finite(result['geometry_tolerance_m']) and 0<result['geometry_tolerance_m']<result['agent_radius_m']/10,'Invalid geometry_tolerance_m range')
    require(result['buffer_quad_segs']>=8 and result['max_navigation_nodes']>=2,'buffer_quad_segs or max_navigation_nodes is too small')
    if result['release_status']=='reviewed':
        require(result.get('review_record'),'Reviewed release parameters require a review_record')
        require(not result['allow_development_scale'],'Reviewed release parameters cannot relax physical scale preconditions')
    return result
