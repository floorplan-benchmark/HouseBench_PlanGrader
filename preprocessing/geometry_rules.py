"""Shared room geometry rules: orientation, adjacency, and entrance overlap tolerance; never loads ground truth."""
import math
from shapely.geometry import shape, Polygon, MultiPolygon, LineString
from shapely.ops import polylabel
from shapely.validation import explain_validity

PROFILE = 'plangrader_1.0'
GEOMETRY_VERSION = 'room_geometry/2026-09-15.3'
ABSOLUTE = ['northwest', 'north', 'northeast', 'west', 'center', 'east', 'southwest', 'south', 'southeast']
RELATIVE = {'left', 'right', 'above', 'below', 'left-above', 'right-above',
            'left-below', 'right-below', 'overlapping-center'}


class EvaluationError(ValueError):
    """Reportable input or evaluation error; prevents uncomputable inputs from being silently marked not applicable."""
    def __init__(self, message, *, code='invalid_input', metric=None):
        super().__init__(message)
        self.code, self.metric = code, metric


def require(condition, message, *, code='invalid_input', metric=None):
    if not condition:
        raise EvaluationError(message, code=code, metric=metric)


def finite(value):
    if not isinstance(value, (float, int)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError, OverflowError):
        return False


def geometry(value, kind='area', *, empty=False, allow_self_intersection=False):
    if value is None:
        require(empty, 'Missing geometry; null is allowed only for explicitly ungenerated rooms')
        return Polygon() if kind == 'area' else LineString()
    require(isinstance(value, dict), 'Geometry must be a GeoJSON-like Polygon/MultiPolygon or LineString/MultiLineString object')
    require('coordinates' in value, 'Geometry object is missing coordinates; cannot treat as an explicit empty instance')
    try:
        def points(obj):
            require(isinstance(obj, (list, tuple)), 'Coordinates must be nested arrays without missing entries or strings')
            if obj and isinstance(obj[0], (float, int)):
                require(len(obj) == 2 and all(finite(x) for x in obj), 'Only finite 2D coordinates are supported')
            else:
                for x in obj: points(x)
        points(value['coordinates'])
        result = shape(value)
    except EvaluationError:
        raise
    except Exception as exc:
        raise EvaluationError(f'Failed to parse geometry: {exc}') from exc
    allowed = {'Polygon', 'MultiPolygon'} if kind == 'area' else {'LineString', 'MultiLineString'}
    require(result.geom_type in allowed, f'Geometry type mismatch: expected {kind}, got {result.geom_type}')
    # Parameter name kept for compatibility; finite collinear/duplicate-point degeneracies in generated outputs also preserve instance identity without turning into empty rooms or repairing geometry.
    # Requirement geometries never enable this path, and other contract errors (e.g. invalid holes) are never relaxed.
    generated_defect = (not result.is_valid and kind == 'area' and
                       explain_validity(result).startswith(('Self-intersection[', 'Ring Self-intersection[',
                                                            'Too few points in geometry component[')))
    accepted_invalid = allow_self_intersection and generated_defect
    require(result.is_valid or accepted_invalid, 'Invalid geometry; the evaluator does not auto-repair self-intersections, degeneracies, or overlapping parts')
    require(empty or not result.is_empty, 'Required geometry cannot be empty')
    if not result.is_empty:
        measure = result.area if kind == 'area' else result.length
        # Self-intersecting or degenerate polygons may have zero algebraic area while still representing a generated instance; retain identity for counting and matching.
        require(math.isfinite(measure) and (measure > 0 or accepted_invalid), 'Geometry measure must be finite and positive')
    return result


def center(poly, rules):
    """Compute room center: centroid if covered, otherwise polylabel for concave polygons, rounded to 3 decimal places."""
    point = poly.centroid
    if not poly.covers(point):
        if isinstance(poly, MultiPolygon):
            # MultiPolygon fallback requires an explicit multipart_center rule in evaluation inputs.
            require(rules.get('multipart_center') == 'largest_component_polylabel',
                    'MultiPolygon centroid lies outside the geometry; an explicit multipart_center rule is required', code='needs_data')
            poly = sorted(poly.geoms, key=lambda p: (-p.area, p.bounds, p.wkb_hex))[0]
        point = polylabel(poly, tolerance=0.005)
    return round(point.x, 3), round(point.y, 3)


def reference_bounds(rules):
    bounds = rules.get('reference_bounds')
    require(isinstance(bounds, list) and len(bounds) == 4 and all(finite(x) for x in bounds),
            'Orientation metrics require fixed reference_bounds', code='needs_data')
    require(bounds[2] > bounds[0] and bounds[3] > bounds[1], 'reference_bounds must have positive width and height')
    require(math.isfinite(bounds[2]-bounds[0]) and math.isfinite(bounds[3]-bounds[1]), 'Reference bounds width or height overflows finite range')
    return bounds


def absolute(poly, rules):
    x0, y0, x1, y1 = reference_bounds(rules)
    x, y = center(poly, rules)
    col = min(2, max(0, int((x-x0)/(x1-x0)*3)))
    row = min(2, max(0, int((y-y0)/(y1-y0)*3)))
    return ABSOLUTE[row*3+col]


def relative(a, b, rules):
    x0, y0, x1, y1 = reference_bounds(rules)
    p, q = center(a, rules), center(b, rules)
    dx, dy = p[0]-q[0], p[1]-q[1]
    tx, ty = (x1-x0)*0.025, (y1-y0)*0.025
    h = 'left' if dx < -tx else 'right' if dx > tx else ''
    v = 'above' if dy < -ty else 'below' if dy > ty else ''
    return '-'.join(x for x in (h, v) if x) or 'overlapping-center'


def valid_bounds(room, bounds, walls):
    """Provided bounds_geometry must cover the net room and stay within the declared wall thickness allowance."""
    allowance = min(0.65, max([w.get('thickness', 0) for w in walls]+[0.12])+0.06)
    return bounds.covers(room) and room.buffer(allowance).covers(bounds)


def validate_bounds(room, bounds, walls):
    require(valid_bounds(room, bounds, walls), 'bounds_geometry is inconsistent with net room geometry or wall thickness', metric='O5')


def segments(poly):
    # Remove collinear redundant vertices so raster-vectorized walls are not fragmented into tiny segments.
    parts = poly.geoms if isinstance(poly, MultiPolygon) else [poly]
    for part in parts:
        simple = part.simplify(0)
        for ring in [simple.exterior, *simple.interiors]:
            yield from zip(ring.coords, list(ring.coords)[1:])


def facing_segments(a, b, gap):
    """Yield parallel facing edge pairs with positive projected overlap; ignores corner touches and end caps."""
    for p, q in segments(a):
        length = math.dist(p, q)
        if length == 0: continue
        ux, uy = (q[0]-p[0])/length, (q[1]-p[1])/length
        nx, ny = -uy, ux
        for r, s in segments(b):
            other_length = math.dist(r, s)
            if other_length == 0: continue
            if abs(ux*(s[1]-r[1])-uy*(s[0]-r[0])) > 1e-8*other_length: continue
            offset = (r[0]-p[0])*nx+(r[1]-p[1])*ny
            if abs(offset) > gap: continue
            lo, hi = sorted(((v[0]-p[0])*ux+(v[1]-p[1])*uy for v in (r, s)))
            lo, hi = max(0, lo), min(length, hi)
            if hi-lo < 0.35: continue
            yield p, (ux, uy), (nx, ny), offset, lo, hi


def visible_intervals(p, u, n, offset, lo, hi, blockers):
    """Subtract interior projections of blockers inside the candidate strip, retaining continuous unblocked intervals."""
    def point(t, d=0): return (p[0]+u[0]*t+n[0]*d,p[1]+u[1]*t+n[1]*d)
    line=LineString([point(lo),point(hi)])
    strip=Polygon([point(lo),point(hi),point(hi,offset),point(lo,offset)]) if abs(offset)>1e-10 else None
    blocked=[]
    def collect(geom):
        if geom.is_empty:return
        if geom.geom_type=='Polygon':coords=geom.exterior.coords
        elif geom.geom_type=='LineString':coords=geom.coords
        elif hasattr(geom,'geoms'):
            for part in geom.geoms:collect(part)
            return
        else:return
        projection=[(x-p[0])*u[0]+(y-p[1])*u[1] for x,y in coords]
        blocked.append((max(lo,min(projection)),min(hi,max(projection))))
    for room in blockers:
        if room.is_empty:continue
        if strip is not None:
            cut=strip.intersection(room)
            if cut.area>1e-10:
                # Process only positive-area intersections so boundary point/line touches do not block the strip.
                parts=list(cut.geoms) if hasattr(cut,'geoms') else [cut]
                for part in parts:
                    if part.area>1e-10:collect(part)
        else:collect(line.intersection(room).difference(room.boundary))
    cursor=lo;result=[]
    for start,end in sorted(blocked):
        if start>cursor:result.append((cursor,start))
        cursor=max(cursor,end)
    if cursor<hi:result.append((cursor,hi))
    return result


def adjacent(a, b, bounds_a, bounds_b, walls, *, other_rooms=(), bounds_validated=False,overlap_area_tolerance=0.):
    """Require at least 0.35 m of continuous unblocked interface; intervening walls must physically lie between the two rooms."""
    if not a.is_valid or not b.is_valid: return False
    if a.intersection(b).area > overlap_area_tolerance: return False
    if not bounds_validated and (not valid_bounds(a, bounds_a, walls) or not valid_bounds(b, bounds_b, walls)): return False
    bound_faces=list(facing_segments(bounds_a,bounds_b,0.035))
    for p, u, n, offset, lo, hi in facing_segments(a, b, 0.65):
        intervals=visible_intervals(p,u,n,offset,lo,hi,[a,b,*(r for r in other_rooms if r.is_valid)])
        def enough(start,end):return any(min(end,y)-max(start,x)>=0.35 for x,y in intervals)
        if not enough(lo,hi):continue
        if abs(offset)<=0.035:return True
        # Provided bounds can only support interfaces between net rooms; occlusion is always tested on the net-room strip.
        for bp,bu,bn,bo,bl,bh in bound_faces:
            if abs(u[0]*bu[1]-u[1]*bu[0])>1e-8:continue
            lateral=(bp[0]-p[0])*n[0]+(bp[1]-p[1])*n[1]
            lateral2=lateral+bo*(bn[0]*n[0]+bn[1]*n[1])
            if not all(min(0,offset)-1e-8<=v<=max(0,offset)+1e-8 for v in (lateral,lateral2)):continue
            base=(bp[0]-p[0])*u[0]+(bp[1]-p[1])*u[1];dot=bu[0]*u[0]+bu[1]*u[1]
            start,end=sorted((base+dot*bl,base+dot*bh))
            if enough(start,end):return True
        for wall in walls:
            r, s = wall['start'], wall['end']
            length = math.dist(r, s)
            if length == 0 or abs(u[0]*(s[1]-r[1])-u[1]*(s[0]-r[0])) > 1e-8*length: continue
            gap = min(0.65, max(0.22, max(0.12, wall.get('thickness', 0))+0.06))
            if abs(offset) > gap: continue
            lateral = (r[0]-p[0])*n[0]+(r[1]-p[1])*n[1]
            if not min(0, offset)-1e-8 <= lateral <= max(0, offset)+1e-8: continue
            wlo, whi = sorted((v[0]-p[0])*u[0]+(v[1]-p[1])*u[1] for v in (r, s))
            if enough(wlo,whi):return True
    return False


def entrance_iou(a, b, kind, tolerance):
    """Symmetric tolerance-buffered IoU; length/area mismatches remain penalized, and tolerance=0 recovers exact IoU."""
    if tolerance == 0: return iou(a, b, kind)
    measure = (lambda x: x.area) if kind == 'area' else (lambda x: x.length)
    ma, mb = measure(a), measure(b)
    if not ma or not mb: return 0.0
    covered_a = measure(a.intersection(b.buffer(tolerance)))
    covered_b = measure(b.intersection(a.buffer(tolerance)))
    overlap = min(ma, mb, (covered_a+covered_b)/2)
    return overlap/(ma+mb-overlap)


def iou(a, b, kind='area'):
    measure = (lambda x: x.area) if kind == 'area' else (lambda x: x.length)
    denominator = measure(a.union(b))
    require(denominator > 0, 'Union measure for IoU must be positive')
    return measure(a.intersection(b)) / denominator
