"""Allocate remaining area within caller-admitted wall-domain faces by distance to same-side room boundaries.

Existing wall axes are pre-cut by the caller, and original room occupancy and protected
voids are already subtracted. This module never expands the admitted domain, never reads
ground truth, and never modifies seed geometries. Distance is approximated by fixed-step
boundary midpoint sampling; each sampled subsegment has length at most sample_step_m, so
nearest-boundary distance sampling error is bounded by half a step.
"""

from collections import defaultdict
import hashlib
import math
from numbers import Real
import struct

import numpy as np
import shapely
from shapely.geometry import GeometryCollection, MultiPoint, MultiPolygon, Polygon
from shapely.ops import unary_union


def _positive_finite(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value) or value <= 0:
        raise ValueError(name + ' must be a finite positive number')
    return float(value)


def _polygon(value, name):
    if not isinstance(value, (Polygon, MultiPolygon)):
        raise TypeError(name + ' must be a Polygon or MultiPolygon')
    if not value.is_valid or not math.isfinite(value.area):
        raise ValueError(name + ' must be a valid geometry with finite area')
    if not np.isfinite(shapely.get_coordinates(value)).all():
        raise ValueError(name + ' coordinates must be finite')
    return value


def _parts(value, kind):
    if value.is_empty:
        return
    if value.geom_type == kind:
        yield value
    elif hasattr(value, 'geoms'):
        for item in value.geoms:
            yield from _parts(item, kind)


def _key(poly):
    return tuple(poly.bounds), shapely.to_wkb(shapely.normalize(poly))


def _voronoi_cells(coordinates, part):
    """Verify GEOS Voronoi area conservation; retry degenerate cocircular sites with deterministic coordinate-hashed perturbation."""
    if len(coordinates) == 1:
        return [part], 0.
    minimum_scale = max(1e-12, 128 * max(math.ulp(abs(v)) for xy in coordinates for v in xy))
    tolerance = max(1e-10, part.area * 1e-9)
    for scale in (0., minimum_scale, minimum_scale * 100):
        points = coordinates
        if scale:
            points = []
            for x, y in coordinates:
                digest = hashlib.blake2b(struct.pack('<dd', x, y), digest_size=16).digest()
                a, b = struct.unpack('<QQ', digest)
                points.append((x + (a / (2**64 - 1) - .5) * scale,
                               y + (b / (2**64 - 1) - .5) * scale))
        try:
            cells = shapely.voronoi_polygons(MultiPoint(points), extend_to=part.envelope, ordered=True).geoms
            clipped = [cell.intersection(part) for cell in cells]
            merged = unary_union(clipped)
            if (len(clipped) == len(coordinates) and part.difference(merged).area <= tolerance and
                    sum(cell.area for cell in clipped) - merged.area <= tolerance):
                return clipped, math.sqrt(2) * scale / 2
        except shapely.errors.GEOSException:
            continue
    raise ValueError('Voronoi subdivision failed to cover the wall domain without overlap')


def _allocate_component(part, seed_groups, step, radius, available_sites):
    tolerance = min(1e-7, step * 1e-4)
    contact_window = part.buffer(tolerance)
    contacts = {}
    for key, row in seed_groups.items():
        contact = row['geometry'].boundary.intersection(part)
        # Prefer exact boundary contact so the tolerance window does not pull short transverse ends into equidistant sampling.
        if contact.length <= max(1e-7, tolerance * 10):
            contact = row['geometry'].boundary.intersection(contact_window)
        if contact.length > max(1e-7, tolerance * 10):
            contacts[key] = contact
    mode = 'positive_length_boundary_contact'
    if not contacts:
        mode = 'nearby_boundary_within_search_radius'
        window = part.buffer(radius)
        for key, row in seed_groups.items():
            if row['geometry'].distance(part) <= radius:
                near = row['geometry'].boundary.intersection(window)
                if near.length > 0:
                    contacts[key] = near
    if not contacts:
        return {}, dict(reason='no_seed_within_search_radius', site_count=0,
                        seed_mode=mode, area_m2=part.area, unallocated_area_m2=part.area)

    specs = []
    requested_sites = 0
    for key in sorted(contacts):
        lines = sorted((shapely.normalize(line) for line in _parts(contacts[key], 'LineString')),
                       key=shapely.to_wkb)
        for line in lines:
            if line.length <= 0:
                continue
            estimate = line.length / step
            if not math.isfinite(estimate) or estimate > available_sites:
                raise ValueError('Wall-domain boundary sampling exceeds max_sites; silent downsampling is disallowed')
            count = max(1, math.ceil(estimate))
            requested_sites += count
            if requested_sites > available_sites:
                raise ValueError('Wall-domain boundary sampling exceeds max_sites; silent downsampling is disallowed')
            specs.append((key, line, count))

    # Coincident sites are resolved by canonical geometry order, independent of room IDs or dict order.
    # Identical geometries remain an indistinguishable group whose Voronoi region is not arbitrarily awarded.
    sites = {}
    for key, line, count in specs:
        for number in range(count):
            point = line.interpolate((number + .5) / count, normalized=True)
            # Round interpolation noise to avoid near-cocircular/collinear sites triggering degenerate GEOS cells.
            coordinate = (round(point.x, 12), round(point.y, 12))
            if coordinate not in sites or key < sites[coordinate]:
                sites[coordinate] = key
    if not sites:
        return {}, dict(reason='no_boundary_sites', site_count=0, seed_mode=mode,
                        area_m2=part.area, unallocated_area_m2=part.area)

    coordinates = sorted(sites)
    owners = [sites[point] for point in coordinates]
    clipped_cells, perturbation = _voronoi_cells(coordinates, part)
    pieces = defaultdict(list)
    indistinguishable = []
    for owner, clipped in zip(owners, clipped_cells):
        if clipped.is_empty or clipped.area <= 0:
            continue
        ids = seed_groups[owner]['room_ids']
        if len(ids) != 1:
            indistinguishable.append(clipped)
        else:
            pieces[ids[0]].append(clipped)
    allocations = {uid: unary_union(items) for uid, items in pieces.items()}
    assigned = unary_union(list(allocations.values()))
    audit = dict(reason='allocated' if not indistinguishable else 'duplicate_seed_geometry_left_unassigned',
                 seed_mode=mode, site_count=len(sites), requested_site_count=requested_sites,
                 numerical_site_perturbation_max_m=perturbation,
                 area_m2=part.area, unallocated_area_m2=part.difference(assigned).area)
    return allocations, audit


def allocate_face(part, room_seeds, sample_step_m=0.01, search_radius_m=0.325, max_sites=20000):
    """Return ``({room_id: added_geometry}, audit)`` with all outputs strictly clipped to ``part``.

    Uses seed boundaries with positive-length contact first; falls back to seeds within
    ``search_radius_m`` when no direct contact exists. Face components are allocated
    independently. Rooms and sampled lines follow canonical geometric order so renaming IDs
    or reordering dicts does not change allocation. Coincident seeds cannot be distinguished
    geometrically and their region is left unassigned and explicitly reported.
    ``max_sites`` bounds total sampled sites across all components in one call and raises
    ValueError if exceeded.
    """
    part = _polygon(part, 'part')
    step = _positive_finite(sample_step_m, 'sample_step_m')
    radius = _positive_finite(search_radius_m, 'search_radius_m')
    if isinstance(max_sites, bool) or not isinstance(max_sites, int) or not 1 <= max_sites <= 200000:
        raise ValueError('max_sites must be an integer between 1 and 200000')
    if not isinstance(room_seeds, dict) or any(not isinstance(uid, str) or not uid for uid in room_seeds):
        raise TypeError('room_seeds must map non-empty string IDs to Polygon/MultiPolygon geometries')
    groups = {}
    skipped = []
    for uid, value in room_seeds.items():
        poly = _polygon(value, 'room_seeds[' + uid + ']')
        if poly.is_empty or poly.area <= 0:
            skipped.append(uid)
            continue
        canonical = shapely.normalize(poly)
        row = groups.setdefault(_key(canonical), dict(geometry=canonical, room_ids=[]))
        row['room_ids'].append(uid)
    pieces = defaultdict(list)
    records = []
    site_count = 0
    requested = 0
    for component in sorted(_parts(part, 'Polygon'), key=_key):
        allocations, audit = _allocate_component(component, groups, step, radius, max_sites - requested)
        site_count += audit['site_count']
        requested += audit.get('requested_site_count', audit['site_count'])
        records.append(audit)
        for uid, area in allocations.items():
            pieces[uid].append(area)
    allocations = {uid: unary_union(items) for uid, items in pieces.items()}
    assigned = unary_union(list(allocations.values())) if allocations else GeometryCollection()
    perturbation = max((row.get('numerical_site_perturbation_max_m', 0.) for row in records), default=0.)
    audit = dict(method='local_sampled_boundary_voronoi/1.0', sample_step_m=step,
                 boundary_distance_sampling_error_bound_m=step / 2 + math.sqrt(2) * .5e-12 + perturbation,
                 site_coordinate_rounding_m=1e-12,
                 numerical_site_perturbation_max_m=perturbation,
                 search_radius_m=radius, max_sites=max_sites, site_count=site_count,
                 room_order='bounds_then_normalized_wkb_no_room_id_tiebreak',
                 duplicate_geometry_room_groups=[sorted(row['room_ids']) for row in groups.values()
                                                 if len(row['room_ids']) > 1],
                 skipped_empty_seed_ids=sorted(skipped), components=records,
                 allocated_area_m2=assigned.area, unallocated_area_m2=part.difference(assigned).area)
    return allocations, audit
