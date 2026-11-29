"""Rotated-square local clear-width coverage: the room-local frame is only used for integration and does not restrict probe orientations."""
import math
import numpy as np
import shapely
from shapely import affinity
from preprocessing.geometry_rules import require

ANGULAR_START=8
ANGULAR_LIMIT=256
ANGULAR_SCORE_TOLERANCE=.005


def canonical_frame(poly):
    # Project the convex hull onto each hull edge direction to compute the minimum-area bounding rectangle.
    # Collinear edges under floating point can yield degenerate boxes in some GEOS versions.
    origin=list(poly.centroid.coords)[0]
    hull=np.asarray(poly.convex_hull.exterior.coords)-origin
    best_area=math.inf
    for edge in np.diff(hull,axis=0):
        length=np.linalg.norm(edge)
        if length==0:continue
        u=edge/length
        v=np.array([-u[1],u[0]])
        a,b=hull@u,hull@v
        lo,hi=a.min(),a.max()
        bottom,top=b.min(),b.max()
        area=(hi-lo)*(top-bottom)
        if area < best_area:
            best_area=area
            rectangle=shapely.Polygon([origin+x*u+y*v for x,y in
                                       [(lo,bottom),(hi,bottom),(hi,top),(lo,top)]])
            phi=math.atan2(u[1],u[0]) % (math.pi/2)
    if abs(phi-math.pi/2)<1e-10 or abs(phi)<1e-10:phi=0.
    centered=affinity.translate(poly,-origin[0],-origin[1])
    local=affinity.rotate(centered,-phi,origin=(0,0),use_radians=True)
    return local,phi,origin,rectangle


def grid(poly,h,max_cells):
    x0,y0,x1,y1=poly.bounds
    cols=max(1,int(math.ceil((x1-x0)/h-1e-9)));rows=max(1,int(math.ceil((y1-y0)/h-1e-9)))
    require(rows*cols<=max_cells,f'O2 grid cell budget exceeded: {rows*cols} > {max_cells}',code='computation_failed',metric='O2')
    xx=x0+np.arange(cols)*h;yy=y0+np.arange(rows)*h
    # Perform exact boolean intersections only on boundary-crossing cells; interior cells are certified via rasterization and boundary masks.
    # Avoid constructing millions of Shapely boxes per orientation while preserving holes and thin components.
    from rasterio.features import rasterize
    from affine import Affine
    transform=Affine(h,0,x0,0,h,y0)
    inside=rasterize([(poly,1)],out_shape=(rows,cols),transform=transform,dtype='uint8').astype(bool)
    boundary=rasterize([(poly.boundary,1)],out_shape=(rows,cols),transform=transform,all_touched=True,dtype='uint8').astype(bool)
    areas=np.where(inside,h*h,0.)
    rr,cc=np.nonzero(boundary)
    cells=shapely.box(xx[cc],yy[rr],xx[cc]+h,yy[rr]+h)
    areas[rr,cc]=shapely.area(shapely.intersection(cells,poly))
    return xx,yy,areas,areas>=h*h*(1-1e-8)


def field(poly,reference,n,max_cells):
    from .square_coverage import levels
    h=reference/n;xx,yy,areas,mask=grid(poly,h,max_cells)
    widths=levels(mask,n)*h
    return widths,xx,yy,areas,mask


def _sweep(poly, dx, dy):
    """Union of a polygon swept along a translation segment, including ring-edge strips, preserving holes and multi-parts."""
    if poly.is_empty:
        return poly
    moved = affinity.translate(poly, dx, dy)
    points, ring = shapely.get_coordinates(shapely.get_rings(shapely.get_parts(poly)), return_index=True)
    a, b = points[:-1], points[1:]
    edge = b - a
    use = (ring[:-1] == ring[1:]) & (np.abs(edge[:,0]*dy-edge[:,1]*dx) > 1e-14)
    a, b = a[use], b[use]
    delta = np.array([dx,dy])
    strips = shapely.polygons(np.stack((a,b,b+delta,a+delta),axis=1))
    return shapely.union_all([poly,moved,*strips], grid_size=1e-10)


def _dilate_square(poly, side):
    return affinity.translate(_sweep(_sweep(poly,side,0.),0.,side),-side/2,-side/2)


def _opening(local, theta, inner, outer, original):
    """Square morphological opening at a fixed angle; distinct inner/outer scales yield conservative angular-interval upper bounds."""
    rotated = shapely.set_precision(affinity.rotate(local,-theta,origin=(0,0),use_radians=True),1e-10)
    x0,y0,x1,y1 = rotated.bounds
    frame = shapely.box(x0-inner,y0-inner,x1+inner,y1+inner)
    forbidden = _dilate_square(frame.difference(rotated), inner)
    centers = rotated.difference(forbidden)
    union = _dilate_square(centers,outer)
    return affinity.rotate(union,theta,origin=(0,0),use_radians=True).intersection(original)


def _edge_angles(poly):
    angles=set()
    for component in shapely.get_parts(poly):
        for ring in (component.exterior,*component.interiors):
            pts=np.asarray(ring.coords)[:-1]
            for i,pt in enumerate(pts):
                a,b=pts[i-1]-pt,pts[(i+1)%len(pts)]-pt
                if not np.any(a) or not np.any(b):continue
                angles.add(round(math.atan2(*b[::-1])%(math.pi/2),12))
                bisector=a/np.linalg.norm(a)+b/np.linalg.norm(b)
                if np.linalg.norm(bisector)>1e-10:
                    angles.add(round((math.atan2(*bisector[::-1])-math.pi/4)%(math.pi/2),12))
    return sorted(angles)


def _blocked_right_corner(poly, side, tol):
    """A convex right-angle vertex can only be covered by an axis-aligned corner square; test that unique placement directly."""
    expanded = poly.buffer(2*tol, join_style='mitre')
    for part in shapely.get_parts(poly):
        part = shapely.geometry.polygon.orient(part, sign=1.)
        for ring in (part.exterior,*part.interiors):
            pts = np.asarray(ring.coords)[:-1]
            for i,vertex in enumerate(pts):
                prev,nxt = pts[i-1]-vertex,pts[(i+1)%len(pts)]-vertex
                if min(np.linalg.norm(prev),np.linalg.norm(nxt)) <= 4*tol:
                    continue
                a,b = prev/np.linalg.norm(prev),nxt/np.linalg.norm(nxt)
                if a[0]*b[1]-a[1]*b[0] >= 0 or abs(a@b)>1e-8:
                    continue
                perpendicular=np.array([a[1],-a[0]])
                square=shapely.Polygon([vertex,vertex+a*side,vertex+(a+perpendicular)*side,vertex+perpendicular*side])
                # Account for the maximum vertex displacement of any feasible nearly-right-angle orientation.
                angle_slack=abs(math.asin(float(np.clip(a@b,-1,1))))
                if not expanded.buffer(math.sqrt(2)*side*angle_slack).covers(square):
                    return vertex.tolist()
    return None


def evaluate(poly,reference,config,*,unit_to_m=1.):
    """Assign a binary clear-width pass/fail score per room in meters with a 1e-7 m numerical tolerance."""
    require(reference>0 and unit_to_m>0,'Reference width and length scale factor must be positive')
    local,phi,origin,rectangle=canonical_frame(poly)
    scale=unit_to_m
    local=shapely.set_precision(affinity.scale(local,xfact=scale,yfact=scale,origin=(0,0)),1e-10)
    side=reference*scale
    short=min(math.dist(a,b) for a,b in zip(rectangle.exterior.coords,list(rectangle.exterior.coords)[1:]))*scale
    components=shapely.get_parts(poly)
    rectangular=(len(components)==1 and not components[0].interiors and
                 rectangle.symmetric_difference(poly).area*scale**2<=max(poly.area*scale**2,1.)*1e-10)
    tol=1e-7
    info=dict(shape_class='rectangle' if rectangular else 'irregular', geometry_area=poly.area,
              reference_width_m=side if rectangular else 1., numeric_tolerance_m=tol,
              reference_source='fixed_function_width' if rectangular else 'irregular_all_locations',
              status='complete', envelope_reference_width_m=side,
              envelope_short_side_m=short, envelope_width_passed=bool(short+tol>=side))
    if rectangular:
        return dict(info,score=float(short+tol>=side),short_side_m=short),None
    # Irregular shapes cannot bypass the room-type width threshold; the bounding envelope is necessary alongside 1 m all-location coverage below.
    if short+tol<side:
        return dict(info,score=0.,reason='functional_envelope_too_narrow',short_side_m=short),None
    # Every component, hole, and concave boundary participates in coverage with no area-fraction exemption.
    side=1.;inner=side-tol
    smallest=min(part.area for part in components)*scale**2
    if smallest < inner**2:
        return dict(info,score=0.,reason='component_smaller_than_reference_square',
                    smallest_component_area_m2=smallest),None
    if short+tol<side:
        return dict(info,score=0.,reason='whole_room_bounds_too_narrow',short_side_m=short),None
    remaining=local
    coverage_blocks={}
    tried=set()
    def add(theta):
        nonlocal remaining
        theta=round(theta%(math.pi/2),12)
        if theta in tried:return False
        tried.add(theta)
        covered=_opening(local,theta,inner,inner,local)
        # Merge equal-size blocks of angle masks; subtract their union from the original room.
        mask=covered.buffer(tol,join_style='mitre')
        level=0
        while level in coverage_blocks:
            mask=shapely.union_all([coverage_blocks.pop(level),mask])
            level+=1
        coverage_blocks[level]=mask
        remaining=local.difference(shapely.union_all(list(coverage_blocks.values())))
        return remaining.is_empty or remaining.area==0.
    def result(pass_,basis):
        return dict(info,score=float(pass_),method=basis,angular_samples=len(tried),
                    uncovered_area_m2=0. if pass_ else remaining.area),None
    if add(0.):return result(True,'all_locations_covered')
    corner=_blocked_right_corner(local,inner,tol)
    if corner is not None:
        return dict(info, score=0., method='blocked_convex_right_corner', corner_room_local_m=corner,
                    frame_origin=origin, frame_angle_rad=phi),None
    # First reject genuinely narrow strips using an optimistic 8-direction upper bound before enumerating all angles.
    def optimistic_residual(count):
        step=math.pi/2/count
        stretch=math.cos(step/2)+math.sin(step/2)
        possible=remaining
        for i in range(count):
            upper=_opening(local,i*step,inner/stretch,side*stretch,local)
            possible=possible.difference(upper.buffer(tol,join_style='mitre'))
            if possible.is_empty:break
        return possible
    possible=optimistic_residual(ANGULAR_START)
    if possible.area>0:
        return dict(info,score=0.,method='uncovered_even_in_angular_upper_bound',
                    proved_uncovered_area_m2=possible.area),None
    angles=_edge_angles(local)
    if len(angles)>24:
        certificate=uncovered_point_certificate(local,remaining,side,tol)
        if certificate is not None:
            return dict(info,score=0.,method='positive_area_uncovered_point_certificate',
                        coverage_certificate=certificate),None
    for theta in angles:
        if add(theta):return result(True,'all_locations_covered')
    count=ANGULAR_START
    while count<=ANGULAR_LIMIT:
        for i in range(count):
            if add(i*math.pi/2/count):return result(True,'all_locations_covered')
        count*=2
    # Distinguish genuinely acute corners from angular discretization residuals; any positive-area square requires an interior angle >= 90 deg at a convex vertex.
    for component in shapely.get_parts(local):
        exterior=shapely.geometry.polygon.orient(component,sign=1.).exterior
        pts=np.asarray(exterior.coords)[:-1]
        for i,v in enumerate(pts):
            a,b=pts[i-1]-v,pts[(i+1)%len(pts)]-v
            if (min(np.linalg.norm(a),np.linalg.norm(b))>4*tol and
                    a[0]*b[1]-a[1]*b[0]<0 and a@b>1e-10*np.linalg.norm(a)*np.linalg.norm(b) and
                    remaining.distance(shapely.Point(v))<=2*tol):
                return result(False,'uncovered_acute_vertex')
    possible=optimistic_residual(ANGULAR_LIMIT)
    if possible.area>0:
        return dict(info,score=0.,method='uncovered_even_in_angular_upper_bound',
                    proved_uncovered_area_m2=possible.area),None
    return result(False,'residual_after_edge_bisector_and_angular_search')


def uncovered_point_certificate(local,remaining,side,tol):
    """Prove a positive-area uncovered patch using all angular interval upper bounds."""
    candidates=[]
    for part in shapely.get_parts(remaining):
        point=part.representative_point()
        if local.contains(point) and point.distance(local.boundary)>4*tol:
            candidates.append(point)
    if not candidates:return None
    points=np.asarray(candidates,dtype=object)
    live=np.ones(len(points),dtype=bool)
    count=ANGULAR_LIMIT;step=math.pi/2/count
    stretch=math.cos(step/2)+math.sin(step/2)
    distances=[]
    for i in range(count):
        upper=_opening(local,i*step,(side-tol)/stretch,side*stretch,local)
        distance=shapely.distance(points,upper)
        distances.append(distance)
        live &= distance>4*tol
        if not live.any():return None
    j=int(np.where(live)[0][0]);point=points[j]
    values=[float(d[j]) for d in distances]
    margin=min(values)-tol
    radius=min(point.distance(local.boundary),margin)/2
    if radius<=tol:return None
    from preprocessing.frozen import digest
    return dict(method='uncovered_in_all_angular_interval_upper_bounds',
        local_geometry_sha256=digest(shapely.geometry.mapping(local)),point_room_local_m=list(point.coords[0]),
        angular_intervals=count,angle_step_rad=step,reference_square_side_m=side,
        conservative_inner_side_m=(side-tol)/stretch,conservative_outer_side_m=side*stretch,
        distance_from_point_to_each_upper_m=values,numeric_tolerance_m=tol,
        proved_uncovered_disk_radius_m=radius,source_geometry_unchanged=True)
