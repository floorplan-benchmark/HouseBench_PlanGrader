"""Join already verified room/door faces in the derived walking surface."""
import math

from shapely.geometry import Polygon
from shapely.ops import unary_union


def join_faces(cut, axis, tolerance):
    """Sweep the cut only along its depth; its projection on the door axis is fixed."""
    (x0, y0), (x1, y1) = axis.coords
    length = math.hypot(x1 - x0, y1 - y0)
    dx, dy = (y0 - y1) * tolerance / length, (x1 - x0) * tolerance / length
    pieces = [cut]
    for ring in (cut.exterior, *cut.interiors):
        points = list(ring.coords)
        for (ax, ay), (bx, by) in zip(points, points[1:]):
            strip = Polygon([(ax-dx, ay-dy), (bx-dx, by-dy),
                             (bx+dx, by+dy), (ax+dx, ay+dy)])
            if strip.area > 0 and strip.is_valid:
                pieces.append(strip)
    return unary_union(pieces)
