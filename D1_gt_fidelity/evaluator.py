"""D1 ground-truth fidelity evaluator across four equal-weight metrics (Macro/Micro IoU averaged into O1, GED, RGB-SSIM, and Panoptic Quality)."""
from pathlib import Path
from copy import deepcopy
import importlib.metadata
import math
import numpy as np
from shapely.errors import GEOSException
from preprocessing.frozen import digest
from preprocessing.storage import write_once
from preprocessing.geometry_rules import require
from .profile import profile
from .contracts import reference,layout,graph
from .iou import semantic_iou
from .pq import panoptic_quality
from .ged import distance
from .rendering import canvas,raster,save_png,display_with_envelope
from .ssim import similarity,roi_from_support
from .representation import prepare,rasterize

METRICS=['O1_semantic_iou_gt','O2_graph_similarity_gt','O3_ssim_gt','O4_panoptic_quality_gt']
IOU_COMPONENTS=['O1a_macro_iou_gt','O1b_micro_iou_gt']
PROTOCOL_VERSION='gt_fidelity/3.0-four-metrics-mean-iou'
KNOWN_ERRORS=(ValueError,KeyError,TypeError,OverflowError,GEOSException)


def failure(exc):
    return dict(status=getattr(exc,'code','invalid_input'),normalized=None,reason=str(exc))


def combined_iou(macro,micro,reason=None):
    """Retain both IoU sub-metrics; do not average remaining metrics if either sub-metric fails."""
    parts=dict(zip(IOU_COMPONENTS,[macro,micro]))
    valid=all(v.get('status')=='complete' and v.get('normalized') is not None for v in parts.values())
    row=dict(components=parts,component_weights={k:.5 for k in IOU_COMPONENTS},
        raw={k:v.get('raw') for k,v in parts.items()},normalized=math.fsum(v['normalized'] for v in parts.values())/2 if valid else None,
        status='complete' if valid else next(v['status'] for v in parts.values() if v.get('status')!='complete' or v.get('normalized') is None))
    if reason:row['reason']=reason
    if not valid:row['reason']='; '.join(v.get('reason') or 'IoU sub-metric incomplete' for v in parts.values() if v.get('normalized') is None)
    return row


def semantic_contract(generated,gt):
    provenance=generated.get('provenance',{})
    require(isinstance(provenance,dict),'Generated provenance must be a JSON object')
    a=generated.get('semantic_contract',provenance.get('semantic_profile'))
    b=gt['layout'].get('semantic_contract',gt['source_provenance'].get('semantic_profile'))
    require(a==b,'Semantic contract mismatch between GT and generated layouts; cannot score across incompatible semantic vocabularies')


def evaluate(generated,gt,output,config=None):
    output=Path(output).resolve()
    require(not output.is_relative_to(Path(__file__).resolve().parent),'Output path must not be inside the D1_gt_fidelity code directory')
    require(not output.exists() or not any(output.iterdir()),'D1 output path must be a new or empty directory')
    p,pid=profile(config)
    result=dict(dimension_key='gt_fidelity',display_index=1,protocol_version=PROTOCOL_VERSION,
        case_id=generated.get('case_id') if isinstance(generated,dict) and isinstance(generated.get('case_id'),str) else None,profile_id=p['profile_id'],profile_sha256=pid,
        input_sha256={},metrics={},score_0_1=None,score_0_5=None,
        primary_score='score_0_1',aggregation_policy='arithmetic_mean_of_four_metrics_with_mean_macro_micro_iou',metric_weights={k:1/len(METRICS) for k in METRICS},
        software_versions={k:importlib.metadata.version(k) for k in ['numpy','shapely','scikit-image','ortools','Pillow']})
    try:
        # Compute digests inside the controlled error boundary so NaN/Inf cannot abort an entire batch.
        # Record GT identity first so invalid generated inputs do not drop reference traceability.
        result['input_sha256']['reference']=digest(gt)
        if isinstance(gt,dict):
            result['reference_id']=gt.get('reference_id') if isinstance(gt.get('reference_id'),str) else None
            result['reference_sha256']=digest(gt)
        result['input_sha256']['generated']=digest(generated)
        if gt is None:
            result.update(status='not_applicable',reason='missing_registered_GT')
        else:
            if isinstance(generated, dict) and isinstance(generated.get('rooms'), list) and any(
                    isinstance(row, dict) and row.get('type') == 'unknown' for row in generated['rooms']):
                require(isinstance(gt, dict) and isinstance(gt.get('layout'), dict)
                        and isinstance(gt['layout'].get('rooms'), list), 'Reference layout is missing a rooms list')
                require(all(isinstance(row, dict) and row.get('type') != 'unknown' for row in gt['layout']['rooms']),
                        'Room type "unknown" is only permitted for invalid rooms on the generated side')
                p=deepcopy(p)
                p['palette']['unknown']=p['conflict_color']
                p['ssim_palette']['unknown']=p['ssim_image']['conflict']
                p['generated_unknown_policy']='extra_false_positive_area_and_instance;no_GT_edit_credit;draw_as_conflict'
                pid=digest(p)
                result['profile_sha256']=pid
            truth=reference(gt,p);prediction=layout(generated,p)
            require(gt['layout']['case_id']==generated['case_id'],'case_id mismatch between GT and generated layouts')
            require(gt['layout']['coordinates']==generated['coordinates'],'Coordinate contract mismatch between GT and generated layouts; automatic alignment is disallowed')
            semantic_contract(generated,gt)
            result['reference_id']=gt['reference_id'];result['reference_sha256']=digest(gt)
            if 'envelope_validation' in truth:
                result['reference_geometry_evidence']=dict(envelope_validation=truth['envelope_validation'])
            result['geometry_evidence']=dict(generated_empty_ids=prediction['empty_ids'],generated_overlaps=prediction['overlaps'],
                generated_self_intersecting_ids=[r['unit_id'] for r in prediction['interpretations']],
                occupancy_policy=p['self_intersection_policy'],quality_validity_restored=False)
            write_once(output/'occupancy_evidence.json',dict(interpretations=prediction['interpretations'],
                original_geometry_sha256=digest([r['geometry'] for r in generated['rooms']]),
                notice='D1 occupancy interpretation only; original input, other dimensions and requirement matching remain unchanged.'))
            # Invalid GT must raise an error even when the prediction is empty; validate GT graph and canvas before scoring.
            gg=graph(truth,p);frame=canvas(gt['canvas']['bounds'],p);a,ae,support_a=raster(truth,frame,p,return_support=True)
            if len(prediction['empty_ids'])==len(prediction['units']):
                result['metrics']={k:dict(normalized=0.,status='complete',reason='generation_empty_override',raw=None) for k in METRICS}
                result['metrics']['O1_semantic_iou_gt']=combined_iou(
                    dict(normalized=0.,status='complete',raw=0.),dict(normalized=0.,status='complete',raw=0.),'generation_empty_override')
                result.update(status='complete',score_0_1=0.,score_0_5=0.,score_display='0.00',score_basis='confirmed_empty_generation')
            else:
                try:
                    iou=semantic_iou(truth,prediction)
                    result['metrics']['O1_semantic_iou_gt']=combined_iou(
                        dict(raw=iou['macro'],normalized=iou['macro'],status='complete'),
                        dict(raw=iou['micro'],normalized=iou['micro'],status='complete'))
                    write_once(output/'semantic_iou_evidence.json',iou)
                except KNOWN_ERRORS as exc:
                    result['metrics']['O1_semantic_iou_gt']=combined_iou(failure(exc),failure(exc))
                try:
                    # Instance-level PQ: per-type maximum-IoU one-to-one assignment with IoU > threshold; splits and merges penalize both SQ and RQ.
                    pq=panoptic_quality(truth,prediction,p['pq']['iou_threshold'])
                    result['metrics']['O4_panoptic_quality_gt']=dict(raw=pq['pq'],normalized=pq['pq'],status='complete',sq=pq['sq'],rq=pq['rq'])
                    write_once(output/'panoptic_quality_evidence.json',pq)
                except KNOWN_ERRORS as exc:result['metrics']['O4_panoptic_quality_gt']=failure(exc)
                try:
                    gp=graph(prediction,p);write_once(output/'graphs.json',dict(reference=gg,generated=gp))
                    result['metrics']['O2_graph_similarity_gt']=distance(gg,gp,p['ged'])
                except KNOWN_ERRORS as exc:result['metrics']['O2_graph_similarity_gt']=failure(exc)
            # Standardized wall-network representation feeds only RGB-SSIM; IoU, PQ, and GED use original room occupancy.
            prepared_a=prepared_b=None
            if result.get('score_basis')!='confirmed_empty_generation':
                try:
                    prepared_a=prepare(truth,p);prepared_b=prepare(prediction,p)
                    write_once(output/'evaluation_representation.json',dict(reference=prepared_a['evidence'],generated=prepared_b['evidence'],
                        input_sha256=result['input_sha256'],evaluation_only=True,other_metrics_use_original_geometry=True))
                except KNOWN_ERRORS as exc:
                    result['metrics']['O3_ssim_gt']=failure(exc)
            # Image scoring is independent of GED: exhausting the graph solver budget must not block SSIM computation.
            try:
                b,be,support_b=raster(prediction,frame,p,return_support=True)
                save_png(output/'gt_layout.png',a);save_png(output/'generated_layout.png',b)
                if result.get('score_basis')!='confirmed_empty_generation':
                    if prepared_a is not None and prepared_b is not None:
                        ea=rasterize(prepared_a,frame,p);eb=rasterize(prepared_b,frame,p)
                        roi=roi_from_support(ea['support'],eb['support'],p)
                        ssim,field=similarity(ea['image'],eb['image'],p,roi=roi)
                        ssim.update(scored_representation=p['ssim_image']['policy'],room_aggregation='none_global_image',
                            scoring_palette_sha256=digest(p['ssim_palette']),input_images=['gt_ssim.png','generated_ssim.png'])
                        result['metrics']['O3_ssim_gt']=ssim
                        save_png(output/'gt_ssim.png',ea['image']);save_png(output/'generated_ssim.png',eb['image'])
                        save_png(output/'gt_evaluation_layout.png',ea['image']);save_png(output/'generated_evaluation_layout.png',eb['image'])
                        save_png(output/'absolute_rgb_difference.png',np.abs(ea['image']-eb['image']))
                        save_png(output/'ssim_roi.png',np.repeat(roi[...,None],3,axis=2).astype(float))
                        save_png(output/'ssim_map.png',np.repeat(np.clip((field.mean(axis=-1)+1)/2,0,1)[...,None],3,axis=2))
                        for name,layer in [('gt',ea),('generated',eb)]:
                            save_png(output/(name+'_overlap_diagnostic.png'),np.repeat(layer['conflict'][...,None],3,axis=2).astype(float))
                        write_once(output/'rgb_ssim_rendering.json',dict(reference=ea['evidence'],generated=eb['evidence'],
                            scored_representation='whole_rgb_layout',palette=p['ssim_palette'],
                            image_policy=p['ssim_image'],roi_policy=p['ssim_aggregation'],
                            evaluation_preview_equals_scoring_images=True))
                write_once(output/'rendering.json',dict(reference=ae,generated=be,palette=p['palette'],profile_sha256=pid,
                    geometry_basis=dict(reference=gt['layout'].get('geometry_basis',dict(
                        source_area_basis='registered_canonical_net_room_region',
                        reference_geometry=gt['source_provenance'].get('reference_geometry'),
                        physical_wall_thickness_normalized=False)),generated=generated.get('geometry_basis')),
                    wall_policy='original_RGB_diagnostic_only_see_evaluation_representation_for_scored_internal_wall_standardization'))
                notices={}
                for name,img,checked in [('gt',a,truth),('generated',b,prediction)]:
                    try:
                        display,notice=display_with_envelope(img,checked,frame,p)
                        save_png(output/(name+'_reference_display.png'),display);notices[name]=notice
                    except ValueError as exc:notices[name]=dict(envelope_drawn=False,scored=False,reason=str(exc))
                write_once(output/'display_layers.json',notices)
            except KNOWN_ERRORS as exc:
                if result.get('score_basis')=='confirmed_empty_generation':
                    # Confirmed empty generation already receives zero under the protocol; diagnostic rendering errors must not override the score.
                    result['rendering_notice']=dict(status='diagnostic_rendering_failed',reason=str(exc),scored=False)
                else:result['metrics']['O3_ssim_gt']=failure(exc)
            complete=all(result['metrics'].get(k,{}).get('normalized') is not None for k in METRICS)
            if complete:
                score=math.fsum(result['metrics'][k]['normalized'] for k in METRICS)/len(METRICS)
                result.update(status='complete',score_0_1=score,score_0_5=5*score,score_display=f'{5*score:.2f}')
            else:
                errors=[v for v in result['metrics'].values() if v['normalized'] is None]
                state=next((v['status'] for v in errors if v['status']=='scoring_precondition_failed'),'evaluation_error')
                result.update(status=state,reason='; '.join(v.get('reason') or v.get('solver_status','incomplete') for v in errors))
    except KNOWN_ERRORS as exc:result.update(status=getattr(exc,'code','invalid_input'),reason=str(exc))
    write_once(output/'profile.json',p)
    result['result_id']=digest(result)
    write_once(output/'d1_result.json',result)
    return result
