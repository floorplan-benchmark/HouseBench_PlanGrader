"""Whole-layout RGB scoring representation for D1 with evidence-backed wall-network standardization and fixed stroke width."""
from itertools import combinations
import math
import numpy as np
import shapely
from shapely.geometry import Polygon,LineString,GeometryCollection,mapping,box
from shapely.ops import unary_union
from preprocessing.geometry_rules import segments,visible_intervals,require
from .contracts import adjacency_data
from .rendering import original_linework,rgb


def line_parts(geom):
    if geom.is_empty:return
    if geom.geom_type in {'LineString','LinearRing'}:
        if geom.length>1e-10:yield LineString(geom.coords)
    elif hasattr(geom,'geoms'):
        for part in geom.geoms:yield from line_parts(part)


def lines_union(values):
    parts=[line for value in values for line in line_parts(value)]
    return unary_union(parts) if parts else GeometryCollection()


def _facing(a,b,max_gap):
    """Enumerate facing parallel boundary pairs without the 0.35 m adjacency length threshold so short partitions are included."""
    for start,end in segments(a):
        length=math.dist(start,end)
        if length<1e-10:continue
        u=((end[0]-start[0])/length,(end[1]-start[1])/length);n=(-u[1],u[0])
        for left,right in segments(b):
            other=math.dist(left,right)
            if other<1e-10 or abs(u[0]*(right[1]-left[1])-u[1]*(right[0]-left[0]))>1e-8*other:continue
            offset=(left[0]-start[0])*n[0]+(left[1]-start[1])*n[1]
            if abs(offset)<=1e-10 or abs(offset)>max_gap:continue
            lo,hi=sorted((v[0]-start[0])*u[0]+(v[1]-start[1])*u[1] for v in (left,right))
            lo,hi=max(0.,lo),min(length,hi)
            if hi-lo>1e-10:yield start,u,n,offset,lo,hi


def _support(line,start,u,n,offset,lo,hi,eps):
    """Yield intervals where a wall or boundary line lies parallel to and centered between facing room edges."""
    coords=list(line.coords)
    for a,b in zip(coords,coords[1:]):
        length=math.dist(a,b)
        if length<1e-10 or abs(u[0]*(b[1]-a[1])-u[1]*(b[0]-a[0]))>1e-8*length:continue
        lateral=(a[0]-start[0])*n[0]+(a[1]-start[1])*n[1]
        if abs(lateral-offset/2)>eps:continue
        low,high=sorted((v[0]-start[0])*u[0]+(v[1]-start[1])*u[1] for v in (a,b))
        low,high=max(lo,low),min(hi,high)
        if high-low>1e-10:yield low,high


def prepare(checked,p):
    """Build the evaluation partition strictly within this layout's wall-network evidence while keeping source geometries unchanged."""
    from .wall_network import build
    return build(checked,p)


def rasterize(prepared,frame,p):
    """Rasterize the prepared layout onto the shared canvas as a whole RGB image; boolean masks are used only for rendering and ROI support."""
    size=frame['size'];scale=frame['scale'];offset=frame['offset'];limit=box(*frame['world_canvas'])
    all_lines=lines_union([prepared['boundaries'],prepared['empty_lines']])
    require(all(limit.covers(poly) for poly in prepared['shapes'].values()) and (all_lines.is_empty or limit.covers(all_lines)),
            'Evaluation representation extends outside the fixed canvas; silent clipping is disallowed',code='scoring_precondition_failed')
    xx,yy=np.meshgrid((np.arange(size)+.5-offset[0])/scale,(np.arange(size)+.5-offset[1])/scale)
    points=shapely.points(np.column_stack([xx.ravel(),yy.ravel()]))
    stroke=p['evaluation_representation']['separator_width_pixels']/(2*scale)
    shapely.prepare(all_lines)
    boundary=shapely.dwithin(all_lines,points,stroke).reshape(size,size) if not all_lines.is_empty else np.zeros((size,size),bool)
    channels={};instances={};coverage=np.zeros((size,size),int)
    image=np.broadcast_to(rgb(p['ssim_image']['background']),(size,size,3)).copy()
    for uid,poly in sorted(prepared['shapes'].items()):
        label=prepared['checked']['units'][uid]['row']['type']
        mask=shapely.contains_xy(poly,xx,yy);coverage+=mask;instances[uid]=mask
        channels.setdefault(label,np.zeros((size,size),bool))
        channels[label]|=mask
        image[mask]=rgb(p['ssim_palette'][label])
    conflict=coverage>1
    image[conflict]=rgb(p['ssim_image']['conflict']);image[boundary]=rgb(p['ssim_image']['boundary'])
    for mask in channels.values():mask[boundary]=False
    # Same-type overlaps disappear in per-class unions; retain conflict and per-instance masks separately so draw order cannot erase them.
    return dict(channels=channels,instance_masks=instances,conflict=conflict,boundary=boundary,image=image,support=(coverage>0)|boundary,
                evidence=dict(separator_width_pixels=p['evaluation_representation']['separator_width_pixels'],
                    separator_width_m=2*stroke,scored_representation='whole_rgb_layout',
                    conflict_pixels=int(conflict.sum()),boundary_pixels=int(boundary.sum()),
                    support_pixels=int(((coverage>0)|boundary).sum()),
                    channel_pixels={k:int(v.sum()) for k,v in channels.items()},palette_used_for_score=True,
                    palette=p['ssim_palette'],background=p['ssim_image']['background'],
                    boundary_color=p['ssim_image']['boundary'],conflict_color=p['ssim_image']['conflict']))

