"""Frozen common semantic vocabulary and rendering protocol; invariant to evaluated models or scores."""
from copy import deepcopy
from preprocessing.frozen import digest
from preprocessing.geometry_rules import require,finite

PALETTE = {
    'living':'#E4D4B8', 'bedroom':'#B8CBD7', 'kitchen':'#BECFB9', 'bathroom':'#C9C4DC',
    'dining':'#E3C3AB', 'balcony':'#D4DCBC', 'study':'#BBCFCB', 'storage':'#CCD0D0',
    'corridor':'#D8CDBF', 'laundry':'#B8D8DD', 'living_dining':'#DBC8A3',
    'living_dining_kitchen':'#D2CFAC',
}
# Fixed categorical RGB colors for the full frozen vocabulary, independent of evaluated cases or observed classes.
SSIM_PALETTE = dict(zip(PALETTE, [
    '#00FF00','#FF0000','#FF00FF','#0040FF','#C0C000','#40C0FF',
    '#00C080','#FF4080','#8000C0','#004080','#008000','#804000']))
DEFAULT = dict(schema='gt_fidelity_profile/1.0',profile_id='gt_fidelity_room_layout_v3_0_four_metrics_mean_iou',
    score_aggregation='four_equal_metrics;semantic_iou=mean(macro,micro);graph;ssim;pq/1.0',
    pq=dict(iou_threshold=0.5,matching='per_type_max_qualified_iou_one_to_one',class_average='macro_over_classes_present_in_gt_or_generated'),
    semantic_level='fixed_common_functions_all_bedroom_subtypes_merged',palette=PALETTE,
    image_size=512,padding_pixels=16,boundary_width_pixels=1.5,boundary_color='#303A40',
    background_color='#FFFFFF',conflict_color='#C84B79',pixel_rule='strict_center_inside_conflict_fill_then_original_boundary_priority',
    boundary_policy='original_submitted_rings_uniform_stroke_no_added_walls',
    ssim_aggregation='roi_union_geometry_and_boundary_window_support/1.0',
    ssim_palette=SSIM_PALETTE,
    ssim_image=dict(policy='whole_rgb_categorical_layout/1.0',background='#FFFFFF',boundary='#202020',conflict='#808080',
        normalization='(1+raw)/2',palette_policy='fixed_maximin_rgb_grid/1.0',
        palette_generation=dict(levels=[0,64,128,192,255],min_channel_span=128,encoded_srgb_luma_weights=[2126,7152,722],
            encoded_srgb_luma_range=[0.15,0.75],candidate_count=59,selection='maximin_squared_rgb_lexicographic_tie',
            anchors=['#FFFFFF','#202020','#808080'])),
    evaluation_representation=dict(policy='explicit_wall_surfaces_planar_cells/3.0',separator_width_pixels=1.5,
        wall_evidence_tolerance_m=0.005,coordinate_gap_tolerance_m=0.002,max_supported_wall_gap_m=0.65,
        network_precision_m=1e-9,seed_area_tolerance_m2=1e-8,
        max_induced_core_radius_m=0.325,allocation_sample_step_m=0.01,max_allocation_sites=20000),
    ssim=dict(data_range=1.,win_size=11,gaussian_weights=True,sigma=1.5,use_sample_covariance=False,K1=.01,K2=.03,channel_axis=-1),
    ged=dict(node_insert=1,node_delete=1,node_substitute=1,edge_insert=1,edge_delete=1,
             max_time_seconds=60.,num_search_workers=1,random_seed=0,max_rooms=40,max_edge_match_variables=200000),
    adjacency_rule='room_geometry/2026-09-15.3',overlap_area_tolerance=1e-10,
    self_intersection_policy='fixed_even_odd_occupancy',out_of_canvas_policy='scoring_precondition_failed',
    release_status='development')


def profile(value=None):
    p=deepcopy(DEFAULT if value is None else value)
    require(isinstance(p,dict) and set(p)==set(DEFAULT),'Incomplete GT fidelity profile fields')
    require(isinstance(p['profile_id'],str) and p['profile_id'].strip(),'profile_id must be a non-empty string')
    # Only numerical resource budgets and image resolution are mutable; changing scoring semantics requires a new version.
    mutable={'image_size','ged','profile_id'}
    require(all(p[k]==DEFAULT[k] for k in p if k not in mutable),'Unsupported modification to frozen GT scoring or rendering semantics')
    require(type(p['image_size']) is int and 32<=p['image_size']<=2048,'image_size is out of supported range [32, 2048]')
    require(p['image_size']>2*p['padding_pixels']+11,'image_size is too small after subtracting padding_pixels and SSIM window size')
    require(isinstance(p['ged'],dict) and set(p['ged'])==set(DEFAULT['ged']),'Incomplete GED configuration fields')
    for k in ['node_insert','node_delete','node_substitute','edge_insert','edge_delete','num_search_workers','random_seed']:
        require(type(p['ged'][k]) is int and p['ged'][k]==DEFAULT['ged'][k],'GED edit costs and deterministic solver settings must match frozen defaults')
    require(finite(p['ged']['max_time_seconds']) and 0<p['ged']['max_time_seconds']<=3600,'Invalid GED max_time_seconds (must be finite and in (0, 3600])')
    for key in ['max_rooms','max_edge_match_variables']:
        require(type(p['ged'][key]) is int and p['ged'][key]>0,'Invalid GED size budget (must be a positive integer)')
    return p,digest(p)
