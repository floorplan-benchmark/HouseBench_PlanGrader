"""Diagnostic evidence facts and geometric summaries for D3 room rationality."""
from pathlib import Path
from copy import deepcopy
import hashlib
import numpy as np
from shapely.geometry import shape
from preprocessing.room_units import validate
from preprocessing.geometry_rules import require


def facts(packet, objective_result, objective_dir):
    validate(packet); rows={r['unit_id']:r for r in objective_result['unit_results']}; result={}
    validity=objective_result.get('spatial_validity')
    visual_ids={u['id']:f'U{i+1:02d}' for i,u in enumerate(packet['units'])}
    for unit in packet['units']:
        if not unit['applicable']:continue
        poly=shape(unit['geometry']) if unit['geometry'] else None
        geom=dict(geometry=unit['geometry'],raw_geometry=unit['raw_geometry'] if unit['invalid_reason'] else None,
                  invalid_reason=unit['invalid_reason'],functions=unit['functions'],role=unit['role'],
                  subordinate_regions=unit['subordinate_regions'],fixed_obstacles=unit['fixed_obstacles'])
        fs=[dict(id='geometry',kind='geometry',value=geom),
            dict(id='boundaries',kind='boundary_roles',value=unit['edges']),
            dict(id='openings',kind='known_openings',value=unit['known_openings']),
            dict(id='entry_reference',kind='entry_reference',value=packet['entry_reference'])]
        tags=list(unit['functions'])
        # Compute diagnostic dimensions using the submitted vector scale without fitting GT or certifying measured clear dimensions.
        factor={'m':1.,'cm':.01,'mm':.001}.get(packet['coordinates']['unit'])
        dimensions_valid=poly is not None and not poly.is_empty and poly.is_valid
        vector_dimensions=dict(policy='input_vector_common_sense/1.0',source_unit=packet['coordinates']['unit'],
            source_scale_quality=packet['scale_quality'],geometry_valid=dimensions_valid,
            status='unknown_length_unit' if factor is None else 'available' if dimensions_valid else 'invalid_generated_geometry',
            area_m2=None,bbox_width_m=None,bbox_height_m=None,obb_short_m=None,obb_long_m=None,
            invalid_reason=unit['invalid_reason'],
            notice='Submitted vector scale used for diagnostic dimension summaries; not a measured-dimension certification. Bounding extents do not prove furniture fit.')
        if factor is not None and dimensions_valid:
            x0,y0,x1,y1=poly.bounds
            rectangle=np.asarray(poly.minimum_rotated_rectangle.exterior.coords)
            sides=np.linalg.norm(np.diff(rectangle,axis=0),axis=1)*factor
            vector_dimensions.update(area_m2=float(poly.area*factor**2),bbox_width_m=float((x1-x0)*factor),
                bbox_height_m=float((y1-y0)*factor),obb_short_m=float(sides.min()),obb_long_m=float(sides.max()))
        fs.append(dict(id='input_vector_dimensions',kind='input_vector_dimensions',value=vector_dimensions))
        if validity is not None:
            state=deepcopy(validity['units'][unit['id']])
            state['visual_id']=visual_ids[unit['id']]
            for conflict in state['conflicts']:
                conflict['other_visual_id']=visual_ids[conflict['other_unit_id']]
            state['area_unit']=packet['coordinates']['unit']+'^2'
            state['area_tolerance']=validity['config']['area_tolerance']
            fs.append(dict(id='spatial_conflicts',kind='spatial_conflicts',value=state))
            if state['confirmed_pair_ids']:tags.append('room_overlap spatial_conflict')
        if poly is not None and not poly.is_empty and poly.is_valid:
            parts=list(getattr(poly,'geoms',[poly]))
            dimensions=dict(area=poly.area,bounds=list(poly.bounds),unit=packet['coordinates']['unit'],
                            component_count=len(parts),hole_count=sum(len(p.interiors) for p in parts),
                            notice='bounds are extents, not minimum clear width or a furniture-fit proof',
                            scale_quality=packet['scale_quality'])
            fs.append(dict(id='dimensions',kind='reliable_dimensions' if packet['scale_quality']=='verified' else 'estimated_dimensions',value=dimensions))
            if len(parts)>1: tags.append('fragmented')
            if sum(len(p.exterior.coords)-1 for p in parts)>4:tags.append('L_shaped indented_or_reentrant')
        else:tags.append('self_intersection empty_geometry')
        width=rows[unit['id']]['O2']
        if width.get('width_map'):
            require(hashlib.sha256((Path(objective_dir)/width['width_map']).read_bytes()).hexdigest()==width['width_map_sha256'],'Width map evidence file has been modified')
            with np.load(Path(objective_dir)/width['width_map'],allow_pickle=False) as data:
                mask=data['cell_areas']>0; idx=np.argwhere(mask)
                values=data['widths'][mask]; order=np.argsort(values,kind='stable')
                sample=order[np.linspace(0,len(order)-1,min(7,len(order)),dtype=int)]
                h=float(data['h']); points=[]
                for row,col in idx[sample]:
                    points.append(dict(axis_xy=[float(data['x'][col]+h/2),float(data['y'][row]+h/2)],
                                       square_size=float(data['widths'][row,col]),cell_area=float(data['cell_areas'][row,col])))
                fs.append(dict(id='width_samples',kind='width_map',value=dict(axis=packet['axis'],grid_h=h,points=points,
                           interpretation='largest covering inscribed square lower-bound samples, not measured passage width')))
            fs.append(dict(id='width_image',kind='image_source',path=str(Path(objective_dir)/width['width_image']),sha256=width['width_image_sha256']))
        if unit['capacity'] is not None: fs.append(dict(id='capacity',kind='capacity',value=unit['capacity']))
        result[unit['id']]=dict(facts=fs,tags=tags)
    return result
