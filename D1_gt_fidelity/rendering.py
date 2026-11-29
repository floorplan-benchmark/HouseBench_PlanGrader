"""Deterministic shared-canvas room layout renderer for GT and generated layouts without order-dependent conflict masking."""
from pathlib import Path
import math
import numpy as np
import shapely
from shapely.geometry import box,LineString,GeometryCollection
from shapely.ops import unary_union
from PIL import Image
from preprocessing.geometry_rules import require
from preprocessing.frozen import digest


def rgb(value):
    return np.array([int(value[i:i+2],16)/255. for i in (1,3,5)],dtype=np.float64)


def canvas(bounds,p):
    x0,y0,x1,y1=bounds;size=p['image_size'];usable=size-2*p['padding_pixels']
    scale=min(usable/(x1-x0),usable/(y1-y0))
    require(math.isfinite(scale) and scale>0,'Canvas scale factor is not finite and positive',code='scoring_precondition_failed')
    offset=[(size-scale*(x1-x0))/2-x0*scale,(size-scale*(y1-y0))/2-y0*scale]
    require(all(math.isfinite(x) for x in offset),'Canvas offset is out of finite numerical range',code='scoring_precondition_failed')
    return dict(bounds=bounds,size=size,scale=scale,offset=offset,
                pixel_rule=p['pixel_rule'],world_canvas=[-offset[0]/scale,-offset[1]/scale,(size-offset[0])/scale,(size-offset[1])/scale])


def original_linework(unit):
    """Extract original closed-ring linework including self-intersections and retraces without inventing walls from occupancy decomposition."""
    raw=unit.get('raw_shape',unit['shape'])
    lines=[]
    for part in getattr(raw,'geoms',[raw]):
        if part.is_empty:continue
        lines.extend(LineString(ring.coords) for ring in [part.exterior,*part.interiors])
    return unary_union(lines) if lines else GeometryCollection()


def raster(checked,contract,p,*,return_support=False):
    size=contract['size'];scale=contract['scale'];offset=contract['offset']
    limit=box(*contract['world_canvas'])
    for uid,r in checked['units'].items():
        linework=original_linework(r)
        require((r['shape'].is_empty or limit.covers(r['shape'])) and (linework.is_empty or limit.covers(linework)),
                f'Room {uid} extends outside the fixed canvas; silent clipping or rescaling is disallowed',code='scoring_precondition_failed')
    xx,yy=np.meshgrid((np.arange(size)+.5-offset[0])/scale,(np.arange(size)+.5-offset[1])/scale)
    centers=shapely.points(np.column_stack([xx.ravel(),yy.ravel()]))
    image=np.broadcast_to(rgb(p['background_color']),(size,size,3)).copy()
    coverage=np.zeros((size,size),dtype=np.int32);boundary=np.zeros((size,size),dtype=bool)
    for uid,r in sorted(checked['units'].items()):
        poly=r['shape'].simplify(0)
        mask=shapely.contains_xy(poly,xx,yy) if not poly.is_empty else np.zeros((size,size),dtype=bool)
        # Conflict color is applied last so iteration order only affects pixels that will be overwritten as conflicts.
        image[mask]=rgb(p['palette'][r['row']['type']]);coverage+=mask
        linework=original_linework(r)
        if not linework.is_empty:
            shapely.prepare(linework)
            boundary|=shapely.dwithin(linework,centers,p['boundary_width_pixels']/(2*scale)).reshape(size,size)
    image[coverage>1]=rgb(p['conflict_color'])
    # Draw all original boundaries on top so overlapping fills cannot hide crossing edges without adding synthetic penalty walls.
    image[boundary]=rgb(p['boundary_color'])
    support=(coverage>0)|boundary
    metadata=dict(conflict_pixels=int(np.count_nonzero(coverage>1)),room_pixels=int(np.count_nonzero(coverage)),
        boundary_pixels=int(np.count_nonzero(boundary)),support_pixels=int(np.count_nonzero(support)),
        stroke_width_pixels=p['boundary_width_pixels'],stroke_width_m=p['boundary_width_pixels']/scale,
        source_wall_thickness_used_for_stroke=False,gaps_between_rooms='preserved_actual_geometry_not_filled_or_snapped',
        boundary_source='original_submitted_rings',canvas=contract,canvas_id=digest(contract),
        content='interpreted_room_fills_and_original_boundaries_no_added_walls_no_text_doors_windows_furniture')
    return (image,metadata,support) if return_support else (image,metadata)


def save_png(path,array):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    Image.fromarray(np.rint(np.clip(array,0,1)*255).astype(np.uint8)).save(path)


def display_with_envelope(image,checked,contract,p):
    """Render diagnostic preview overlaid with each layout's own declared envelope; SSIM still compares only the shared room layer without copying GT envelopes."""
    from preprocessing.geometry_rules import geometry
    declared=checked['source'].get('envelope')
    if declared is None:return image.copy(),dict(envelope_drawn=False,scored=False,reason='no_independently_exported_envelope')
    require(isinstance(declared,dict) and declared.get('basis') and declared.get('source'),'Envelope is missing basis or source metadata')
    poly=geometry(declared.get('geometry'));size=contract['size'];scale=contract['scale'];offset=contract['offset']
    require(box(*contract['world_canvas']).covers(poly),'Diagnostic envelope extends outside the fixed canvas; silent clipping is disallowed')
    xx,yy=np.meshgrid((np.arange(size)+.5-offset[0])/scale,(np.arange(size)+.5-offset[1])/scale)
    centers=shapely.points(np.column_stack([xx.ravel(),yy.ravel()]))
    mask=shapely.dwithin(poly.boundary,centers,1.25/scale).reshape(size,size)
    output=image.copy();output[mask]=rgb('#2B725C')
    return output,dict(envelope_drawn=True,scored=False,basis=declared['basis'],source=declared['source'],
                       color='#2B725C',interpretation='diagnostic_envelope_not_added_to_SSIM_room_layout_layer')
