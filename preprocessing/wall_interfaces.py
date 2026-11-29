"""Recover room-wall spatial associations strictly from net rooms and actual wall segments without reading model or ground-truth data."""

from copy import deepcopy
from itertools import combinations
import math

from shapely.geometry import MultiPolygon, Polygon,LineString,shape,mapping
from shapely.ops import unary_union

from .geometry_rules import finite, require, segments, visible_intervals


_EPS = 1e-10


def _number(value):
    """Normalize floating-point trailing noise so reversed walls, repeated inputs, and re-runs yield identical results."""
    result = round(float(value), 12)
    return 0.0 if result == 0 else result


def _point(value):
    return [_number(value[0]), _number(value[1])]


def _facing(a, b, max_gap):
    """Enumerate positive-length parallel facing edge candidates; true facing orientation is verified by blocker occlusion over the full strip."""
    for p, q in segments(a):
        length = math.dist(p, q)
        if length <= _EPS:
            continue
        u = ((q[0] - p[0]) / length, (q[1] - p[1]) / length)
        n = (-u[1], u[0])
        for r, s in segments(b):
            other_length = math.dist(r, s)
            if other_length <= _EPS:
                continue
            if abs(u[0] * (s[1] - r[1]) - u[1] * (s[0] - r[0])) > 1e-8 * other_length:
                continue
            offset = (r[0] - p[0]) * n[0] + (r[1] - p[1]) * n[1]
            if abs(offset) <= _EPS or abs(offset) > max_gap + _EPS:
                continue
            lo, hi = sorted((v[0] - p[0]) * u[0] + (v[1] - p[1]) * u[1] for v in (r, s))
            lo, hi = max(0.0, lo), min(length, hi)
            if hi - lo > _EPS:
                yield p, u, n, offset, lo, hi


def _line_key(pair, start, end, thickness):
    """Merge intervals only when sharing room pair, collinear line, and wall thickness; never bridge across blocked gaps."""
    start, end = sorted((tuple(start), tuple(end)))
    length = math.dist(start, end)
    u = ((end[0] - start[0]) / length, (end[1] - start[1]) / length)
    n = (-u[1], u[0])
    key = (tuple(pair), _number(u[0]), _number(u[1]),
           _number(start[0] * n[0] + start[1] * n[1]), _number(thickness))
    return key, start[0] * u[0] + start[1] * u[1], end[0] * u[0] + end[1] * u[1]


def resolve_wall_interfaces(rooms, walls, *, evidence_tolerance_m=0.005, max_gap_m=0.65):
    """Return ``(resolved_walls, audit)`` while leaving inputs untouched.

    ``rooms`` maps ``{room_id: Polygon/MultiPolygon}`` and ``walls`` is the unified
    wall list. Declared ``room_ids`` are audited only and do not restrict spatial
    room-pair discovery. Each output wall is a sub-interval of an input wall jointly
    supported by parallel net boundaries, wall thickness, centerline alignment (or
    explicit wall surface), and an unblocked strip, with no 0.35 m minimum length.
    Unsupported source wall portions appear only in ``audit``. Invalid and empty
    rooms do not participate.

    ``audit['source_segments']`` records each used source wall's full
    ``start/end/thickness``, ``source_index``, ``declared_room_ids``,
    ``resolved_wall_indices``, and ``evidence``. Each evidence record logs the
    actual room pair, clipped endpoints, measured gap, and centerline offset; full
    source lines serve only as wall-network intersection evidence and do not imply
    full-length room interface support.
    """
    require(isinstance(rooms, dict) and all(isinstance(uid, str) for uid in rooms),
            'Wall interface resolution requires a dict mapping string room IDs to geometries')
    require(isinstance(walls, list), 'walls must be a list')
    require(finite(evidence_tolerance_m) and evidence_tolerance_m >= 0,
            'evidence_tolerance_m must be a finite non-negative number')
    require(finite(max_gap_m) and max_gap_m > 0, 'max_gap_m must be a finite positive number')
    active, skipped = {}, []
    for uid, poly in sorted(rooms.items()):
        require(isinstance(poly, (Polygon, MultiPolygon)), 'Net room geometry must be a Polygon or MultiPolygon')
        if poly.is_empty or not poly.is_valid or not math.isfinite(poly.area) or poly.area <= 0:
            skipped.append(uid)
        else:
            active[uid] = poly

    sources = []
    for index, wall in enumerate(walls):
        require(isinstance(wall, dict), 'Each wall entry must be a dictionary')
        ids = wall.get('room_ids')
        require(isinstance(ids, list) and len(ids) == 2 and
                all(isinstance(uid, str) for uid in ids) and
                len(set(ids)) == 2 and set(ids) <= set(rooms), 'Wall room_ids must reference two distinct known rooms')
        for key in ('start', 'end'):
            coord = wall.get(key)
            require(isinstance(coord, (list, tuple)) and len(coord) == 2 and
                    all(finite(value) for value in coord), 'Wall segment endpoints must be finite 2D coordinates')
        require(math.isfinite(math.dist(wall['start'], wall['end'])) and
                math.dist(wall['start'], wall['end']) > 0, 'Wall segment length must be finite and positive')
        thickness = wall.get('thickness', 0)
        require(finite(thickness) and thickness >= 0, 'Invalid wall thickness')
        surface=wall.get('surface_geometry')
        if surface is not None:
            from .geometry_rules import geometry
            geometry(surface)
        sources.append(dict(source_index=index, declared_room_ids=list(ids),surface_geometry=deepcopy(surface),
                            start=list(wall['start']), end=list(wall['end']),
                            thickness=thickness, evidence=[]))

    groups = {}
    for aid, bid in combinations(active, 2):
        a, b = active[aid], active[bid]
        if a.intersection(b).area > 0:
            continue
        blockers = [a, b, *(poly for uid, poly in active.items() if uid not in {aid, bid})]
        for p, u, n, offset, lo, hi in _facing(a, b, max_gap_m):
            visible = None
            for source in sources:
                if abs(source['thickness'] - abs(offset)) > evidence_tolerance_m + _EPS:
                    continue
                r, s = source['start'], source['end']
                length = math.dist(r, s)
                if abs(u[0] * (s[1] - r[1]) - u[1] * (s[0] - r[0])) > 1e-8 * length:
                    continue
                lateral = (r[0] - p[0]) * n[0] + (r[1] - p[1]) * n[1]
                center_offset = abs(lateral - offset / 2)
                surface=shape(source['surface_geometry']) if source['surface_geometry'] is not None else None
                if center_offset > evidence_tolerance_m + _EPS and surface is None:
                    continue
                # Explicit wall surfaces support asymmetric walls; centerline-only walls still enforce midpoint verification.
                if not min(0,offset)-_EPS<=lateral<=max(0,offset)+_EPS:continue
                projected = [((v[0] - p[0]) * u[0] + (v[1] - p[1]) * u[1], v) for v in (r, s)]
                wlo, whi = sorted(t for t, _ in projected)
                wlo, whi = max(lo, wlo), min(hi, whi)
                if whi - wlo <= _EPS:
                    continue
                if visible is None:
                    visible = visible_intervals(p, u, n, offset, lo, hi, blockers)
                for left, right in visible:
                    low, high = max(wlo, left), min(whi, right)
                    if high - low <= _EPS:
                        continue
                    if surface is not None:
                        pt=lambda t,d:(p[0]+u[0]*t+n[0]*d,p[1]+u[1]*t+n[1]*d)
                        strip=Polygon([pt(low,0),pt(high,0),pt(high,offset),pt(low,offset)])
                        if not surface.buffer(evidence_tolerance_m).covers(strip):continue
                    def endpoint(t):
                        # Reuse the original source endpoint when already at the clip boundary to avoid projection drift on rotated walls.
                        for projection, vertex in projected:
                            if abs(t - projection) <= _EPS:
                                return _point(vertex)
                        return _point((p[0] + u[0] * t + n[0] * lateral,
                                       p[1] + u[1] * t + n[1] * lateral))
                    endpoints = sorted((endpoint(low), endpoint(high)))
                    if math.dist(*endpoints) <= _EPS:
                        continue
                    start, end = endpoints
                    key, x, y = _line_key([aid, bid], start, end, source['thickness'])
                    groups.setdefault(key, []).append((x, y, start, end))
                    evidence = dict(room_ids=[aid, bid], start=start, end=end,
                                    gap_m=_number(abs(offset)), center_offset_m=_number(center_offset),
                                    support_basis='explicit_wall_surface' if surface is not None else 'symmetric_axis_thickness')
                    if evidence not in source['evidence']:
                        source['evidence'].append(evidence)

    resolved, group_indices = [], {}
    for key, intervals in sorted(groups.items()):
        pair, _, _, _, thickness = key
        merged = []
        for lo, hi, start, end in sorted(intervals):
            if merged and lo <= merged[-1][1] + _EPS:
                if hi > merged[-1][1]:
                    merged[-1][1], merged[-1][3] = hi, end
            else:
                merged.append([lo, hi, start, end])
        group_indices[key] = []
        for lo, hi, start, end in merged:
            index = len(resolved)
            resolved.append(dict(room_ids=list(pair), start=start, end=end, thickness=thickness))
            group_indices[key].append((index, lo, hi))

    used, unsupported = [], []
    surfaces_by_index={}
    for source in sources:
        if not source['evidence']:
            unsupported.append(source['source_index'])
            continue
        indices = set()
        for evidence in source['evidence']:
            key, lo, hi = _line_key(evidence['room_ids'], evidence['start'], evidence['end'], source['thickness'])
            indices.update(index for index, left, right in group_indices[key]
                           if min(hi, right) - max(lo, left) > _EPS)
        source['resolved_wall_indices'] = sorted(indices)
        if source['surface_geometry'] is not None:
            for index in indices:surfaces_by_index.setdefault(index,[]).append(shape(source['surface_geometry']))
        source['evidence'].sort(key=lambda row: (row['room_ids'], row['start'], row['end']))
        used.append(source)
    for index,polygons in surfaces_by_index.items():
        row=resolved[index]
        slab=LineString([row['start'],row['end']]).buffer(row['thickness']+evidence_tolerance_m,cap_style=2)
        clipped=[g.intersection(slab) for g in polygons]
        def polygon_parts(g):
            if g.geom_type=='Polygon':return [g]
            return [p for child in getattr(g,'geoms',[]) for p in polygon_parts(child)]
        region=unary_union([p for g in clipped for p in polygon_parts(g)])
        if not region.is_empty:row['surface_geometry']=mapping(region.normalize())
    audit = dict(policy='spatial_wall_interfaces/1.0', source_geometry_modified=False,
                 evidence_tolerance_m=evidence_tolerance_m, max_gap_m=max_gap_m,
                 declared_wall_count=len(walls), resolved_wall_count=len(resolved),
                 skipped_room_ids=skipped, declared_walls=deepcopy(walls),
                 unsupported_source_indices=unsupported, source_segments=used)
    return resolved, audit
