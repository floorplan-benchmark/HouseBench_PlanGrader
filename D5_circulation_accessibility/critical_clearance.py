"""Certify disconnection of a positive-clearance disk using an optimistic planar domain.

Each included rectangle is forbidden to the disk centre. Missing or non-orthogonal
walls are ignored. Thus a path in this relaxation does not prove real access, but a
disconnection proves failure. Integer cell boundaries distinguish exact contact
from a positive-width passage without enlarging the agent.
"""
import math

import numpy as np
from scipy.ndimage import generate_binary_structure, label

LATTICE = 10**9
METHOD = "metric_decimal_lattice/1.0"


def lines(geometry):
    if geometry.geom_type in ("LineString", "LinearRing"):
        yield geometry
    else:
        for part in getattr(geometry, "geoms", []):
            yield from lines(part)


def _lattice_point(point):
    scaled = tuple(round(value * LATTICE) for value in point)
    for value, integer in zip(point, scaled):
        if abs(integer / LATTICE - value) > 32 * math.ulp(max(1.0, abs(value))):
            return None
    return scaled


def arrangement(floor, barriers, radius):
    """Partition the plane by closed strips of true radius and inscribed endpoint squares."""
    rho = round(radius * LATTICE)
    if abs(rho / LATTICE - radius) > math.ulp(radius):
        return None

    rectangles = []
    segments = skipped = 0
    endpoint_half_side = math.isqrt(rho * rho // 2)
    for geometry in (floor.boundary, barriers):
        for line in lines(geometry):
            points = list(line.coords)
            for start, end in zip(points, points[1:]):
                first, last = _lattice_point(start), _lattice_point(end)
                if first is None or last is None:
                    skipped += 1
                    continue
                x, y = first
                right, top = last
                if x == right and y != top:
                    strip = (x-rho, min(y, top), x+rho, max(y, top))
                elif y == top and x != right:
                    strip = (min(x, right), y-rho, max(x, right), y+rho)
                else:
                    continue
                rectangles.append(strip)
                segments += 1
                e = endpoint_half_side
                for xx, yy in (first, last):
                    rectangles.append((xx-e, yy-e, xx+e, yy+e))
    if not rectangles:
        return None

    rect = np.unique(np.asarray(rectangles, dtype=np.int64), axis=0)
    xs, ys = np.unique(rect[:, [0, 2]]), np.unique(rect[:, [1, 3]])
    # One unobstructed frame represents the unbounded exterior component.
    pad = 4 * rho + LATTICE
    xs = np.r_[xs[0]-pad, xs, xs[-1]+pad]
    ys = np.r_[ys[0]-pad, ys, ys[-1]+pad]
    if len(xs) * len(ys) > 5_000_000:
        return None
    count = np.zeros((len(ys), len(xs)), np.int32)
    left, right = np.searchsorted(xs, rect[:, [0, 2]]).T
    bottom, top = np.searchsorted(ys, rect[:, [1, 3]]).T
    for row, col, change in ((bottom, left, 1), (top, right, 1), (bottom, right, -1), (top, left, -1)):
        np.add.at(count, (row, col), change)
    free = count.cumsum(0).cumsum(1)[:-1, :-1] == 0
    regions, number = label(free, generate_binary_structure(2, 1))
    metadata = dict(method="integer_arrangement_of_inscribed_wall_strips_and_endpoint_squares",
                    scope="optimistic_whole_plane_including_exterior_and_ignoring_unrepresented_obstacles",
                    agent_radius_m=radius, lattice_m=1/LATTICE,
                    maximum_coordinate_error="32 floating ulps; no physical-width allowance",
                    certified_segments=segments, off_grid_segments_ignored=skipped,
                    positive_area_components=int(number))
    return xs, ys, regions, metadata, rect


def _components_at(point, xs, ys, regions):
    # Include both sides of a cell boundary when the query point is within one grid unit.
    indices = []
    for value, breaks in zip((point.x, point.y), (xs, ys)):
        scaled = value * LATTICE
        if scaled < breaks[0] or scaled > breaks[-1]:
            return {int(regions[0, 0])}
        lo = np.searchsorted(breaks, scaled-1, side="left") - 1
        hi = np.searchsorted(breaks, scaled+1, side="right") - 1
        indices.append(range(max(0, lo), min(len(breaks)-2, hi)+1))
    return {int(regions[y, x]) for x in indices[0] for y in indices[1] if regions[y, x]}


def certificate(scene, forbidden, start, end):
    if scene.config.get("positive_clearance_proof") != METHOD or scene.fail_uncertainties:
        return None
    key = tuple(sorted(forbidden))
    if not hasattr(scene, "_critical_arrangements"):
        scene._critical_arrangements = {}
    if key not in scene._critical_arrangements:
        _, floor = scene._domain(key, False)
        scene._critical_arrangements[key] = arrangement(floor, scene.barriers, scene.r)
    data = scene._critical_arrangements[key]
    if data is None:
        return None
    xs, ys, regions, metadata, _ = data
    source = _components_at(start, xs, ys, regions)
    target = _components_at(end, xs, ys, regions)
    if not source or not target or source & target:
        return None
    return dict(metadata, start_components=sorted(source), end_components=sorted(target))


def entry_gate_certificate(scene, hosts, floor):
    if scene.config.get("positive_clearance_proof") != METHOD or scene.fail_uncertainties or not hosts:
        return None
    data = arrangement(floor, scene.barriers, scene.r)
    if data is None:
        return None
    _, _, _, metadata, rectangles = data
    gates = []
    for host in hosts:
        if "outer_v" not in host:
            return None
        lo, hi = sorted(host["project"](q)[0] for q in host["segment"].coords)
        raw = [host["world"](t, host["outer_v"]) for t in (lo, hi)]
        first, last = map(_lattice_point, raw)
        if first is None or last is None:
            return None
        x, y = first
        right, top = last
        if x == right and y != top:
            low, high = sorted((y, top))
            spans = rectangles[(rectangles[:, 0] <= x) & (rectangles[:, 2] >= x)][:, [1, 3]]
        elif y == top and x != right:
            low, high = sorted((x, right))
            spans = rectangles[(rectangles[:, 1] <= y) & (rectangles[:, 3] >= y)][:, [0, 2]]
        else:
            return None
        cursor = low
        for left, right in sorted(map(tuple, spans)):
            if left > cursor:
                break
            cursor = max(cursor, right)
        if cursor < high:
            return None
        gates.append(raw)
    return dict(metadata, entire_selected_exterior_faces_blocked=gates)
