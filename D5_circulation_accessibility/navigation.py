"""Continuous geometric pathfinding for actual openings and a fixed swept disk without repairing generated geometry.

Two center domains bracket the exact swept-disk domain: a conservative domain constructs
and segment-certifies passing routes, while disconnection in the optimistic domain certifies
failure. Critical contact, numerical discrepancy, and computation budgets return unknown.
Room denominators and task semantics are handled by the evaluator; this module supplies
verifiable geometric evidence only.
"""
from __future__ import annotations

from collections import defaultdict, deque
from copy import deepcopy
import hashlib
import json
import math

from shapely import constrained_delaunay_triangles
from shapely.errors import GEOSException
from shapely.geometry import GeometryCollection, LineString, Point, Polygon, mapping, shape
from shapely.ops import nearest_points, polylabel, unary_union
from preprocessing import unit_lineage
from preprocessing.aperture_interfaces import validate_aperture, unusable_opening_evidence, unconnected_drawn_door
from preprocessing.aperture_eligibility import select as eligible_aperture
from preprocessing import numerical_components
from .portal_contact import join_faces


def _parts(geom, kind="Polygon"):
    if geom.is_empty:
        return []
    if geom.geom_type == kind:
        return [geom]
    return [p for g in getattr(geom, "geoms", []) for p in _parts(g, kind)]


def _union(items):
    return unary_union([g for g in items if not g.is_empty])


def _point(point):
    return point if isinstance(point, Point) else Point(point)


def _xy(point):
    return [float(point.x), float(point.y)]


def _key(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode("utf-8")).hexdigest()[:18]


def _read_geometry(value):
    result = shape(value) if value is not None else Polygon()
    if not result.is_valid:
        raise ValueError("invalid_geometry_no_automatic_repair")
    return result


def _edges(geom):
    for part in _parts(geom):
        for ring in [part.exterior, *part.interiors]:
            coordinates = list(ring.coords)
            for a, b in zip(coordinates, coordinates[1:]):
                if a != b:
                    yield a, b


class CirculationScene:
    """Constructed from a unified frozen preprocessing packet; never reads model directories or GT."""

    def __init__(self, packet, config):
        self.packet, self.config = packet, dict(config)
        radius = config.get("agent_radius_m")
        if isinstance(radius, bool) or not isinstance(radius, (int, float)) or not math.isfinite(radius) or radius <= 0:
            raise ValueError("agent_radius_m must be explicitly configured as a positive finite number")
        self.r = float(radius)
        self.tol = float(config.get("geometry_tolerance_m", 1e-6))
        self.quad = int(config.get("buffer_quad_segs", 32))
        self.max_nodes = int(config.get("max_navigation_nodes", 30000))
        if not 0 < self.tol < self.r or self.quad < 8 or self.max_nodes < 2:
            raise ValueError("Invalid geometry tolerance, buffer quad segments, or navigation node limit")
        self.lineage = unit_lineage.build(packet["units"])
        self.context = unit_lineage.circulation_context(packet.get("circulation_context") or {}, self.lineage)
        self.units = {u["id"]: u for u in packet["units"]}
        self.states = (packet.get("spatial_validity") or {}).get("units", {})
        self.issues, self.fail_uncertainties, self.pass_uncertainties = [], [], []
        self._geoms, self._blocked, self._target_results = {}, [], {}
        self._domains, self._meshes = {}, {}
        self._query_count = 0
        self.evidence = dict(schema="d5_navigation_evidence/1.0", openings=[], geometry={}, queries=[],
                             method="continuous_offset_bracketing_constrained_triangulation_exact_sweep_certification",
                             agent_radius_m=self.r, geometry_tolerance_m=self.tol,
                             buffer_quad_segs=self.quad, contact_rule="uncertified_critical_contact_is_unknown")
        self._prepare_geometry()
        self._prepare_openings()
        self._prepare_free_space()
        self.entry_result = self._entry()
        if self.entry_result.get('local_exterior_patch_only') and self.entry_result['status']=='pass':
            from .entry_access import check_local_crossing
            self.entry_result=check_local_crossing(self,self.entry_result)
        if self.entry_result.get('reason') in {'entry_has_multiple_unresolved_interior_roots','entry_local_aperture_interaction_unresolved','entry_clearance_uncertain'}:
            from .entry_access import resolve
            self.entry_result=resolve(self,self.entry_result)
        self.evidence["entry"] = self.entry_result
        self.evidence["geometry"].update(issues=self.issues, fail_uncertainties=self.fail_uncertainties,
                                        pass_uncertainties=self.pass_uncertainties)

    def _issue(self, reason, *, prevents_fail=False, prevents_pass=False):
        if reason not in self.issues:
            self.issues.append(reason)
        if prevents_fail and reason not in self.fail_uncertainties:
            self.fail_uncertainties.append(reason)
        if prevents_pass and reason not in self.pass_uncertainties:
            self.pass_uncertainties.append(reason)

    def _prepare_geometry(self):
        for uid, unit in self.units.items():
            state = self.states.get(uid, {}).get("status", "unknown")
            numerical_components.validate(unit)
            try:
                _read_geometry(unit.get("geometry"))  # Preserve original protocol type validation.
                geom = numerical_components.physical_geometry(unit)
            except (ValueError, GEOSException):
                geom = Polygon()
                self._issue("invalid_unit_geometry:" + uid)
            invalid = unit.get("invalid_reason") or state in {"invalid", "conflict"}
            if invalid:
                # Use the frozen even-odd occupancy of original edges as a barrier; never repair or traverse invalid rooms.
                if not geom.is_empty:
                    self._blocked.append(geom)
                occupancy = self.states.get(uid, {}).get("occupancy_evidence") or {}
                if occupancy.get("geometry") is not None:
                    self._blocked.append(_read_geometry(occupancy["geometry"]))
                    continue
                for raw in unit.get("raw_geometry", []):
                    try:
                        original = _read_geometry(raw)
                        self._blocked.append(original)
                    except (ValueError, GEOSException):
                        self._issue("unresolved_invalid_occupancy:" + uid, prevents_pass=True)
                continue
            if state == "unknown":
                self._issue("spatial_validity_unknown:" + uid, prevents_pass=True, prevents_fail=True)
            if not geom.is_empty:
                self._geoms[uid] = geom
        self.room_floor = _union(self._geoms.values())
        walls, obstacles, separators = [], [], []
        for field, collection, kind in [("walls", walls, "area"), ("fixed_obstacles", obstacles, "area"),
                                        ("separators", separators, "line")]:
            for item in self.context.get(field, []):
                try:
                    geom = _read_geometry(item.get("geometry"))
                    expected = {"LineString", "MultiLineString"} if kind == "line" else {"Polygon", "MultiPolygon"}
                    if geom.geom_type not in expected or geom.is_empty:
                        raise ValueError("invalid_obstacle_or_separator")
                    collection.append(geom)
                except (ValueError, GEOSException):
                    self._issue("invalid_" + field + ":" + str(item.get("id")), prevents_pass=True, prevents_fail=True)
        self.prohibited_unlabelled = {}
        if self.config.get("explicit_unlabelled_transit") == "forbidden":
            for row in self.context.get("unassigned_spaces", []):
                if str(row.get("source_type", "")).strip().lower() == "unknown":
                    geom = _read_geometry(row["geometry"])
                    if geom.geom_type not in {"Polygon", "MultiPolygon"} or geom.is_empty:
                        raise ValueError("invalid explicit unlabelled floor")
                    self.prohibited_unlabelled[row["id"]] = geom
            self.evidence["geometry"]["explicit_unlabelled_transit"] = dict(
                policy="forbidden", source_ids=sorted(self.prohibited_unlabelled),
                other_unassigned_residuals_unchanged=True, no_room_reclassification=True)
        self.walls, self.obstacles = _union(walls), _union(obstacles + self._blocked + list(self.prohibited_unlabelled.values()))
        # Functional boundaries require real doors or open passages; provided separator lines may represent internal partitions.
        self.separators = _union([g.boundary for g in self._geoms.values()] + separators)
        if self.context.get("separator_mode") not in {"room_boundaries", "provided"}:
            self._issue("separator_interpretation_unknown", prevents_pass=True, prevents_fail=True)
        if self.context.get("geometry_completeness") != "complete":
            self._issue("geometry_not_complete", prevents_fail=True)
        unresolved = self.context.get("unresolved_opening_observations", [])
        if unresolved or self.context.get("opening_resolution_status") == "partial":
            # Complete source observation does not imply all doors are resolved; unmodeled potential
            # passages cannot be dropped from known geometry or treated as wall cuts or traversable edges.
            self._issue("opening_resolution_incomplete", prevents_fail=True)
            self.evidence["geometry"]["unresolved_opening_observations"] = deepcopy(unresolved)
        if self.context.get("obstacles_status") not in {"none", "provided"}:
            self._issue("fixed_obstacles_unknown", prevents_pass=True)
        self.evidence["geometry"].update(floor_geometry=mapping(self.room_floor), walls_geometry=mapping(self.walls),
                                        fixed_obstacles_geometry=mapping(self.obstacles), invalid_spaces_blocked=True,
                                        numerical_component_evidence={uid:deepcopy(u['numerical_component_evidence'])
                                            for uid,u in self.units.items() if u.get('numerical_component_evidence')})

    def _local(self, line):
        a, b = list(line.coords)
        length = line.length
        tangent = ((b[0] - a[0]) / length, (b[1] - a[1]) / length)
        normal = (-tangent[1], tangent[0])

        def project(p):
            d = (p[0] - a[0], p[1] - a[1])
            return d[0] * tangent[0] + d[1] * tangent[1], d[0] * normal[0] + d[1] * normal[1]

        def world(u, v):
            return (a[0] + u * tangent[0] + v * normal[0], a[1] + u * tangent[1] + v * normal[1])

        return length, project, world

    def _parallel_sides(self, geom, project):
        sides = []
        for a, b in _edges(geom):
            u0, v0 = project(a); u1, v1 = project(b)
            if abs(v1 - v0) <= self.tol * 1e-2 and abs(u1 - u0) > self.tol:
                sides.append((min(u0, u1), max(u0, u1), (v0 + v1) / 2))
        return sides

    def _axis_overlap(self,line,interface):
        """Absorb only floating-point collinearity roundoff along shared edges; 1e-8 m never bridges wall thickness or pixel snapping."""
        length,project,world=self._local(line);segments=[]
        for edge in _parts(interface,'LineString'):
            for a,b in zip(edge.coords,list(edge.coords)[1:]):
                u0,v0=project(a);u1,v1=project(b)
                if max(abs(v0),abs(v1))>self.tol*.01:continue
                lo,hi=max(0.,min(u0,u1)),min(length,max(u0,u1))
                if hi-lo>self.tol:segments.append(LineString([world(lo,0),world(hi,0)]))
        return _union(segments)

    def _hosts(self, line, opening):
        """Segment openings by actual host interfaces; declaring multiple rooms never creates an all-to-all clique."""
        length, project, world = self._local(line)
        declared = set(opening.get("room_ids", []))
        role = opening.get("role", "interior")
        hosts = []
        entries = list(self._geoms.items())
        eps = max(self.tol * 8, min(self.r * .001, 1e-4))
        if opening.get('aperture') and not declared<=set(self._geoms):
            return []  # Confirmed invalid sub-segments are pre-filtered by shared rules; genuinely unknown hosts remain unknown.
        portal=validate_aperture(opening,self._geoms,self.walls) if opening.get('aperture') else None
        if portal:
            components=portal.get('components') or [dict(portal,axis_segment=list(line.coords))]
            for component in components:
                faces=component['faces'];actual=LineString(component['axis_segment'])
                host=dict(rooms=[f['room_id'] for f in faces],segment=actual,
                    corridor=component['cut'],basis='validated_explicit_wall_aperture',
                    source_axis=list(line.coords),component_id=component.get('id'))
                sides=component.get('physical_faces')
                if role=='interior' and (len(faces)!=2 if not sides else len([s for s in sides if s['kind']=='rooms'])!=2):continue
                if role=='entry':
                    if (len(faces)!=1 if not sides else len([s for s in sides if s['kind']=='rooms'])!=1) or not component['external_face']:continue
                    _,local_project,local_world=self._local(actual)
                    v0=local_project(faces[0]['segment'][0])[1];v1=local_project(component['external_face'][0])[1]
                    host.update(inside_sign=1 if v0>v1 else -1,inner_v=v0,outer_v=v1,
                                world=local_world,project=local_project)
                hosts.append(host)
            # Never merge fragments separated by solid masonry into a wide door; each passage enters continuous clearance solving independently.
            return hosts
        for index, (uid, geom) in enumerate(entries):
            if declared and uid not in declared:
                continue
            if role == "interior":
                # Actual partial internal separators within the same functional space also require an opening; room IDs need not differ across the door.
                internal = line.intersection(self.separators).intersection(geom)
                for segment in _parts(internal, "LineString"):
                    if segment.length <= self.tol:
                        continue
                    middle = segment.interpolate(.5, normalized=True)
                    u, v = project(middle.coords[0])
                    if geom.contains(Point(world(u, v + eps))) and geom.contains(Point(world(u, v - eps))):
                        hosts.append(dict(rooms=[uid], segment=segment, corridor=Polygon(), basis="actual_internal_separator_with_floor_on_both_sides"))
                for vid, other in entries[index + 1:]:
                    if declared and vid not in declared:
                        continue
                    interface = self._axis_overlap(line,geom.boundary.intersection(other.boundary))
                    for segment in _parts(interface, "LineString"):
                        if segment.length <= self.tol:
                            continue
                        middle = segment.interpolate(.5, normalized=True)
                        u, v = project(middle.coords[0])
                        positive, negative = Point(world(u, v + eps)), Point(world(u, v - eps))
                        if (geom.contains(positive) and other.contains(negative)) or (geom.contains(negative) and other.contains(positive)):
                            hosts.append(dict(rooms=[uid, vid], segment=segment, corridor=Polygon(), basis="exact_shared_room_boundary"))
            else:
                for segment in _parts(self._axis_overlap(line,geom.boundary.intersection(self.room_floor.boundary)), "LineString"):
                    if segment.length <= self.tol:
                        continue
                    middle = segment.interpolate(.5, normalized=True); u, v = project(middle.coords[0])
                    for sign in (-1, 1):
                        inside, outside = Point(world(u, v + sign * eps)), Point(world(u, v - sign * eps))
                        if geom.contains(inside) and not self.room_floor.covers(outside) and not self.walls.contains(outside):
                            hosts.append(dict(rooms=[uid], segment=segment, corridor=Polygon(), basis="exact_external_room_boundary",
                                              inside_sign=sign, inner_v=v, outer_v=v, world=world, project=project))
        if self.walls.is_empty:
            return hosts
        # Thick-wall openings only carve strips fully supported by the actual wall footprint; never bridge unknown gaps.
        sides = {uid: self._parallel_sides(g, project) for uid, g in entries}
        wall_sides = self._parallel_sides(self.walls, project)
        for uid, geom in entries:
            if declared and uid not in declared:
                continue
            for lo, hi, v0 in sides[uid]:
                choices = [(vid, s) for vid, _ in entries if vid != uid and (not declared or vid in declared) for s in sides[vid]] if role == "interior" else [(None, s) for s in wall_sides]
                for vid, (lo2, hi2, v1) in choices:
                    lower, upper = max(0., lo, lo2), min(length, hi, hi2)
                    if upper - lower <= self.tol or abs(v1 - v0) <= self.tol or min(v0, v1) > self.tol or max(v0, v1) < -self.tol:
                        continue
                    sign = 1 if v0 > v1 else -1
                    mid = (lower + upper) / 2
                    if not geom.contains(Point(world(mid, v0 + sign * eps))):
                        continue
                    if vid is not None and not self._geoms[vid].contains(Point(world(mid, v1 - sign * eps))):
                        continue
                    if vid is None and _union([self.room_floor, self.walls]).covers(Point(world(mid, v1 - sign * eps))):
                        continue
                    corridor = Polygon([world(lower, v0), world(upper, v0), world(upper, v1), world(lower, v1)])
                    if not self.walls.covers(corridor):
                        continue
                    segment = LineString([world(lower, 0), world(upper, 0)])
                    item = dict(rooms=[uid] if vid is None else sorted([uid, vid]), segment=segment, corridor=corridor,
                                basis="verified_actual_wall_footprint")
                    if vid is None:
                        item.update(inside_sign=sign, inner_v=v0, outer_v=v1, world=world, project=project)
                    hosts.append(item)
        unique = {}
        for host in hosts:
            unique[(tuple(sorted(host["rooms"])), host["segment"].normalize().wkb_hex, host["corridor"].normalize().wkb_hex)] = host
        return list(unique.values())

    def _prepare_openings(self):
        self._opening_hosts, self._cuts, self._corridors = {}, [], []
        for opening in self.context.get("openings", []):
            oid = str(opening.get("id", "unnamed"))
            evidence = dict(id=oid, kind=opening.get("kind"), role=opening.get("role", "interior"), status=None, reason=None, hosts=[])
            self.evidence["openings"].append(evidence)
            unusable=unusable_opening_evidence(opening,geometry_completeness=self.context.get('geometry_completeness'))
            if unusable is None:
                unusable=unconnected_drawn_door(opening,self._geoms,self.context.get('geometry_completeness'))
            if unusable is not None:
                evidence.update(status='fail',reason='confirmed_unusable_generated_opening',
                                geometry_validity=unusable,source_opening=deepcopy(opening))
                # Retain evidence for confirmed unusable outputs without cutting walls, creating corridors, marking unknown, or fabricating hosts.
                continue
            if opening.get("kind") == "window":
                evidence.update(status="excluded", reason="window_is_not_passage")
                continue
            integrity=self.packet.get('dwelling_integrity',{})
            confirmed_bad={uid for uid,state in self.states.items() if state.get('status') in {'invalid','conflict'}}
            confirmed_bad.update(set(integrity.get('excluded_unit_ids',[]))-set(integrity.get('unknown_unit_ids',[])))
            declared=set(opening.get('room_ids',[]))
            bad_hosts=sorted(declared & confirmed_bad)
            selected,host_selection=eligible_aperture(opening,confirmed_bad)
            if host_selection:evidence['host_selection']=host_selection
            # Confirmed invalid rooms remain barriers; their doors cannot form valid passages and do not represent missing wall data.
            # Unresolved multi-host composite openings still proceed to geometric verification so valid sub-interfaces are not discarded.
            if selected is None:
                evidence.update(status='fail',reason='opening_only_has_invalid_or_conflicting_host' if declared<=confirmed_bad else 'opening_to_confirmed_unusable_host',
                                confirmed_unusable_host_ids=bad_hosts,source_opening=deepcopy(opening),
                                host_failure_evidence=dict(invalid_host_unit_ids=bad_hosts,
                                    geometry_completeness=self.context.get('geometry_completeness'),no_floor_or_opening_added=True),
                                host_evidence={uid:dict(spatial_status=self.states.get(uid,{}).get('status'),
                                    excluded_by_dwelling_integrity=uid in integrity.get('excluded_unit_ids',[])) for uid in bad_hosts})
                continue
            opening=selected
            if opening.get("kind") not in {"door", "open_passage"}:
                evidence.update(status="unknown", reason="opening_kind_unknown")
                self._issue("opening_unknown:" + oid, prevents_fail=True)
                continue
            try:
                coordinates = opening.get("segment")
                if not isinstance(coordinates, (list, tuple)) or len(coordinates) != 2:
                    raise ValueError("opening_segment_requires_two_endpoints")
                line = LineString(coordinates)
                if not line.is_valid or line.length <= self.tol or len(line.coords[0]) != 2:
                    raise ValueError("opening_segment_invalid")
                width = opening.get("effective_width")
                if opening.get("width_status") != "known" or isinstance(width, bool) or not isinstance(width, (int, float)) or not math.isfinite(width):
                    raise ValueError("effective_width_unknown")
                if width < 0 or width > line.length + self.tol:
                    raise ValueError("effective_width_inconsistent_with_segment")
                if width <= self.tol:
                    evidence.update(status="fail", reason="zero_effective_width")
                    continue
                if width < line.length - self.tol:
                    # Having a narrower effective width without its located clear span forbids centering, shifting, or widening either side.
                    raise ValueError("effective_width_requires_located_clear_segment")
                from .opening_bounds import cannot_admit_agent
                # Never treat missing geometry as narrow; only a conservative upper bound on a complete known cut certifies non-passability.
                bounded=None if any(s.get('status')=='unknown' for s in self.states.values()) else cannot_admit_agent(
                    opening,self.context,self._geoms,self.walls,self.r,self.tol,self.quad)
                if bounded is not None:
                    source_cut=shape(opening['aperture']['cut_geometry'])
                    # Preserve the original aperture void for swept-disk clearance; never refill a real opening as solid wall just because the agent cannot pass.
                    self._cuts.append(source_cut);self._corridors.append(source_cut)
                    evidence.update(status='fail',reason='connected_source_cut_cannot_admit_configured_agent',
                        capacity_bound=bounded,source_opening=deepcopy(opening),
                        physical_connectivity_status='unknown_not_declared_zero_air_or_light',
                        passage_edge_created=False)
                    continue
                hosts = self._hosts(line, opening)
                if not hosts:
                    if self.config.get("unresolved_interface_distance_bound"):
                        from .interface_clearance import blocked_interface
                        bound=blocked_interface(opening,self.context,self.walls,self.r,self.tol)
                        if bound:
                            self._cuts.append(line)
                            evidence.update(status="fail",reason="source_interface_inside_proved_forbidden_disk_center_region",
                                            capacity_bound=bound,source_opening=deepcopy(opening),passage_edge_created=False)
                            continue
                    denied = self._excluded_unknown_sides(opening)
                    if denied is not None:
                        for component in denied["components"]:
                            # Retain the actual hole for body clearance on the labelled side.
                            self._cuts.append(component["cut"])
                            self._corridors.append(component["cut"])
                        evidence.update(status="fail", reason="passage_requires_explicit_unlabelled_floor",
                            policy="explicit_unlabelled_transit_forbidden", excluded_source_space_ids=denied["ids"],
                            physical_opening_preserved=True, passage_edge_created=False)
                        continue
                    status, reason, facts = self._unhosted_opening(line, opening)
                    evidence.update(status=status, reason=reason, host_failure_evidence=facts)
                    if status == "unknown":
                        self._issue("opening_unknown:" + oid, prevents_fail=True)
                    continue
                self._opening_hosts[oid] = hosts
                for host in hosts:
                    corridor, segment = host["corridor"], host["segment"]
                    source_corridor = corridor
                    if not corridor.is_empty and host["basis"] in {"validated_explicit_wall_aperture", "verified_actual_wall_footprint"}:
                        # Only overlap the two certified faces, along wall depth. A buffer
                        # around the entire cut would also widen the jambs and merge doors.
                        corridor = join_faces(corridor, segment, min(self.tol, 1e-6))
                        host["corridor"] = corridor
                    cut = corridor if not corridor.is_empty else segment
                    self._cuts.append(cut)
                    if not corridor.is_empty:
                        self._corridors.append(corridor)
                    evidence["hosts"].append(dict(room_ids=host["rooms"], segment=list(segment.coords),
                                                   corridor_geometry=mapping(source_corridor), width_m=segment.length, basis=host["basis"]))
                    if corridor is not source_corridor:
                        evidence["hosts"][-1].update(walking_corridor_geometry=mapping(corridor),
                            face_join_depth_m=min(self.tol, 1e-6))
                widths=[host['segment'].length for host in hosts]
                evidence.update(status="verified", reason="actual_interfaces_verified",
                                effective_width_m=max(widths),declared_effective_width_m=width,
                                verified_continuous_widths_m=widths)
            except (TypeError, ValueError, GEOSException) as exc:
                evidence.update(status="unknown", reason=str(exc))
                self._issue("opening_unknown:" + oid, prevents_fail=True)

    def _excluded_unknown_sides(self, opening):
        if not self.prohibited_unlabelled or not opening.get("aperture"):
            return None
        portal = validate_aperture(opening, self._geoms, self.walls)
        if not portal or not portal.get("components"):
            return None
        ids = set()
        for component in portal["components"]:
            sides = component.get("physical_faces") or []
            excluded = []
            for side in sides:
                uid = side.get("source_space_id")
                if side["kind"] == "unassigned" and uid in self.prohibited_unlabelled:
                    if self.prohibited_unlabelled[uid].equals(shape(side["geometry"])):
                        excluded.append(uid)
            if not excluded:
                return None
            ids.update(excluded)
        return dict(components=portal["components"], ids=sorted(ids))

    def _unhosted_opening(self, line, opening):
        """Certify clearly invalid outputs as failures; only input, numerical, or unsupported host cases remain unknown.

        In zero-wall-thickness mode, all actual shared edges and exterior boundaries are already
        enumerated, so a door far from all actual occupancy is confirmed floating rather than
        missing data to be patched with a fabricated corridor. Near-aligned boundary segments remain
        numerically unknown, and complex non-parallel thick-wall hosts are not forced to fail.
        """
        blocked = _union(self._blocked)
        all_occupancy = _union([self.room_floor, blocked, self.walls])
        distance = lambda g: None if g.is_empty else line.distance(g)
        facts = dict(valid_floor_distance_m=distance(self.room_floor),
                     invalid_occupancy_distance_m=distance(blocked), actual_wall_distance_m=distance(self.walls),
                     generated_occupancy_distance_m=distance(all_occupancy),
                     geometry_completeness=self.context.get("geometry_completeness"),
                     no_floor_or_opening_added=True)
        retained = (self.context.get("geometry_precision") or {}).get("retained_rounded_room_ids", [])
        if (self.context.get("geometry_completeness") != "complete" or retained
                or self.context.get("opening_resolution_status") == "partial"
                or self.context.get("unresolved_opening_observations")):
            return "unknown", "no_verified_continuous_host_interface", facts
        if all_occupancy.is_empty or line.distance(all_occupancy) > self.tol:
            return "fail", "opening_segment_in_confirmed_generated_void", facts
        if not self.walls.is_empty:
            return "unknown", "unsupported_or_unresolved_actual_wall_host", facts
        boundaries = _union([g.boundary for g in [*self._geoms.values(), *self._blocked]])
        # Do not fail on tiny source coordinate discrepancies, and never snap actual doors or rooms.
        exact = line.intersection(boundaries).length
        nearby = line.intersection(boundaries.buffer(self.tol)).length
        length, project, _ = self._local(line)
        near_parallel = max([max(0., min(length, hi) - max(0., lo))
                             for geom in [*self._geoms.values(), *self._blocked]
                             for lo, hi, offset in self._parallel_sides(geom, project)
                             if 0 < abs(offset) <= self.tol] + [0.])
        facts.update(exact_boundary_overlap_m=exact, near_boundary_overlap_m=nearby,
                     near_parallel_unaligned_overlap_m=near_parallel)
        if near_parallel > self.tol:
            return "unknown", "opening_boundary_alignment_at_precision_limit", facts
        invalid_hosts = []
        for uid, unit in self.units.items():
            if not (unit.get("invalid_reason") or self.states.get(uid, {}).get("status") in {"invalid", "conflict"}):
                continue
            evidence = self.states.get(uid, {}).get("occupancy_evidence") or {}
            value = evidence.get("geometry") or unit.get("geometry")
            if value is not None:
                geometry = _read_geometry(value)
                if line.intersection(geometry).length > self.tol:
                    invalid_hosts.append(uid)
        if invalid_hosts:
            facts["invalid_host_unit_ids"] = invalid_hosts
            return "fail", "opening_only_has_invalid_or_conflicting_host", facts
        return "fail", "opening_has_no_actual_continuous_host_interface", facts

    def _prepare_free_space(self):
        self.corridors = _union(self._corridors)
        self.remaining_walls = self.walls.difference(self.corridors)
        self.floor = _union(_parts(_union([self.room_floor, self.corridors]).difference(_union([self.remaining_walls, self.obstacles]))))
        self.barriers = self.separators.difference(_union(self._cuts).buffer(self.tol*.01))
        self.evidence["geometry"].update(actual_free_floor=mapping(self.floor), remaining_separators=mapping(self.barriers),
                                        verified_wall_corridors=mapping(self.corridors))

    def _center_domain(self, floor, barriers, conservative):
        # Boolean ops may retain zero-area lines; keep only polygonal floor parts while explicit wall lines stay in barriers.
        floor=_union(_parts(floor))
        if floor.is_empty:
            return Polygon()
        # Account for the worst-case chord error of inscribed buffer polygons instead of treating Shapely buffers as exact circles.
        radius = (self.r + self.tol) / math.cos(math.pi / (4 * self.quad)) if conservative else max(0., self.r - self.tol)
        forbidden = _union([floor.boundary, barriers]).buffer(radius, quad_segs=self.quad)
        return floor.difference(forbidden)

    def _domain(self, forbidden_ids=(), conservative=True):
        key = (tuple(sorted(set(forbidden_ids))), conservative)
        if key not in self._domains:
            forbidden = _union([self._geoms[x] for x in key[0] if x in self._geoms])
            floor = self.floor.difference(forbidden)
            domain = self._center_domain(floor, self.barriers, conservative)
            self._domains[key] = (domain, floor)
        return self._domains[key]

    def _clearance(self, line, floor, barriers=None):
        barriers = self.barriers if barriers is None else barriers
        floor=_union(_parts(floor))
        if not floor.covers(line):
            return 0.
        return min(line.distance(floor.boundary), float("inf") if barriers.is_empty else line.distance(barriers))

    def target_result(self, uid):
        if uid in self._target_results:
            return self._target_results[uid]
        result = dict(status=None, targets=[], reason=None, unit_id=uid)
        unit = self.units[uid]
        state = self.states.get(uid, {}).get("status", "unknown")
        if unit.get("invalid_reason") or state in {"invalid", "conflict"}:
            result.update(status="fail", reason="confirmed_invalid_generated_unit")
        elif uid not in self._geoms:
            result.update(status="fail", reason="empty_generated_unit")
        elif state == "unknown":
            result.update(status="unknown", reason="spatial_validity_unknown")
        else:
            floor = self._geoms[uid].intersection(self.floor)
            conservative = self._center_domain(floor, self.barriers, True)
            optimistic = self._center_domain(floor, self.barriers, False)
            solid = sorted(_parts(conservative), key=lambda p: (p.bounds, p.normalize().wkb_hex))
            possible = _parts(optimistic)
            if self.config.get("unresolved_geometry_witness"):
                from .numerical_witness import prune
                solid,removed_lo=prune(self,floor,solid)
                possible,removed_hi=prune(self,floor,possible)
                if removed_lo or removed_hi:
                    self.evidence["geometry"].setdefault("barrier_distance_upper_bounds",{})[uid]=dict(conservative=removed_lo,optimistic=removed_hi,agent_radius_m=self.r)
            if self.config.get("unresolved_geometry_witness") and solid and possible and len(solid)!=len(possible):
                from .numerical_witness import target_component_certificate
                refined=target_component_certificate(self,floor,solid,possible)
                if refined:
                    possible,certificate=refined
                    self.evidence["geometry"].setdefault("target_component_certificates",{})[uid]=certificate
            if not possible:
                result.update(status="fail", reason="room_cannot_contain_agent")
            elif not solid or len(solid) != len(possible):
                result.update(status="unknown", reason="target_components_at_clearance_precision_limit")
            else:
                for index, component in enumerate(solid):
                    # Pole of inaccessibility depends only on this room component, never on entry or doorway proximity.
                    point = polylabel(component, tolerance=max(self.tol * 8, self.r / 100))
                    if self._clearance(point, floor) < self.r:
                        result.update(status="unknown", reason="target_clearance_not_certified")
                        break
                    result["targets"].append(dict(id=f"target:{uid}:{index}", point=_xy(point),
                                                   component_area_m2=component.area,
                                                   minimum_clearance_m=self._clearance(point, floor)))
                if result["status"] is None:
                    result.update(status="pass", reason="all_positive_area_room_center_components_registered")
        self._target_results[uid] = result
        return result

    def targets(self, uid):
        return self.target_result(uid)["targets"]

    def _entry_aperture_interactions(self, opening, hosts):
        """List other source cuts that could influence local disk clearance at the entry without confusing piecewise width with union capacity."""
        try:
            raw = (opening.get("aperture") or {}).get("cut_geometry")
            region = _read_geometry(raw) if raw is not None else _union(
                [h["corridor"] if not h["corridor"].is_empty else h["segment"] for h in hosts])
            if region.is_empty:
                return [dict(id=opening["id"], reason="entry_support_not_determined")]
            nearby = []
            for other in self.context.get("openings", []):
                if other["id"] == opening["id"] or other.get("kind") == "window":
                    continue
                resolved = next((e for e in self.evidence["openings"] if e["id"] == other["id"]), {})
                if resolved.get("reason") == "confirmed_unusable_generated_opening":
                    continue  # Confirmed unusable source records cannot enlarge the walkable domain.
                raw = (other.get("aperture") or {}).get("cut_geometry")
                cut = _read_geometry(raw) if raw is not None else LineString(other["segment"])
                if not cut.is_valid:
                    raise ValueError("other_opening_support_invalid")
                distance = float(region.distance(cut))
                if distance <= 2 * self.r + self.tol:
                    nearby.append(dict(id=other["id"], distance_m=distance,
                                       reason="other_source_cut_within_agent_influence_neighborhood"))
            return nearby
        except (KeyError, TypeError, ValueError, GEOSException) as error:
            return [dict(id=opening["id"], reason="entry_local_support_not_certified", detail=str(error))]

    def _entry(self):
        entry = self.context.get("entry") or {}
        oid = entry.get("opening_id")
        result = dict(id="entry", status="unknown", reason=None, opening_id=oid)
        if any(o.get("role") == "entry" for o in self.context.get("unresolved_opening_observations", [])):
            return dict(result, reason="unresolved_actual_entry_observation")
        if entry.get("status") == "missing":
            drawn = [o for o in self.evidence['openings'] if o['role']=='entry' and o['kind']=='door']
            if drawn and all(o['status']=='fail' for o in drawn):
                return dict(result,status='fail',reason='all_drawn_entry_openings_confirmed_unusable',
                            observed_opening_ids=[o['id'] for o in drawn])
            return dict(result, status="fail", reason="confirmed_missing_entry")
        if entry.get("status") != "provided":
            return dict(result, reason="entry_not_determined")
        opening = next((o for o in self.context.get("openings", []) if o.get("id") == oid), None)
        if opening is None or opening.get("role") != "entry":
            return dict(result, reason="entry_opening_not_identified")
        hosts = self._opening_hosts.get(oid, [])
        if not hosts:
            ev = next((e for e in self.evidence["openings"] if e["id"] == oid), {})
            return dict(result, status="fail" if ev.get("status") == "fail" else "unknown", reason=ev.get("reason", "entry_interface_not_verified"))
        interactions = self._entry_aperture_interactions(opening, hosts)
        if interactions and all(h['segment'].length<2*self.r-self.tol for h in hosts):
            from .opening_bounds import complete_entry_union_bound
            bound=complete_entry_union_bound(self.context,
                {uid:numerical_components.physical_geometry(u) for uid,u in self.units.items()},
                self.walls,sorted({uid for h in hosts for uid in h['rooms']}),self.r,self.tol,self.quad)
            if bound is not None:
                return dict(result,status='fail',reason='complete_aperture_union_blocks_external_agent_access',
                            capacity_bound=bound,nearby_source_apertures=interactions)
        if (self.context.get('geometry_completeness')=='complete'
                and self.context.get('opening_resolution_status')!='partial'
                and not self.context.get('unresolved_opening_observations')
                and not interactions
                and all(h['segment'].length<2*self.r-self.tol for h in hosts)):
            # Every continuous clear span of the actual entry is narrower than the agent diameter,
            # independently proving non-traversability; unresolved interior doors cannot override this local proof.
            return dict(result,status='fail',reason='entry_clear_width_below_agent_diameter',
                        verified_continuous_widths_m=[h['segment'].length for h in hosts],agent_diameter_m=2*self.r)
        if len({tuple(h["rooms"]) for h in hosts}) > 1:
            return dict(result, reason="entry_has_multiple_unresolved_interior_roots")
        unknown = bool(interactions)
        for host in hosts:
            segment = host["segment"]
            if segment.length < 2 * self.r - self.tol:
                continue
            if segment.length <= 2 * self.r + self.tol:
                unknown = True
                continue
            world, project = host["world"], host["project"]
            lower, _ = project(segment.coords[0]); upper, _ = project(segment.coords[-1])
            lower, upper = sorted([lower, upper])
            sign, v0, v1 = host["inside_sign"], host["inner_v"], host["outer_v"]
            depth = self.r * 1.1 + self.tol * 8
            patch = Polygon([world(lower, v1), world(upper, v1), world(upper, v1 - sign * depth * 2), world(lower, v1 - sign * depth * 2)])
            entry_room = self._geoms[host["rooms"][0]]
            local_floor = _union(_parts(_union([self.floor.intersection(entry_room), host["corridor"], patch]).difference(self.obstacles)))
            outside_zone = patch.difference(_union([self.room_floor, self.walls]))
            for conservative in (True, False):
                local_centers = self._center_domain(local_floor, self.barriers, conservative)
                inside_domain, _ = self._domain((), conservative)
                for component in _parts(local_centers):
                    starts = _parts(component.intersection(outside_zone))
                    ends = _parts(component.intersection(inside_domain).intersection(self._geoms[host["rooms"][0]]))
                    if not starts or not ends:
                        continue
                    if not conservative:
                        unknown = True
                        continue
                    outside = sorted(starts, key=lambda p: (-p.area, p.bounds))[0].representative_point()
                    # Fixed reference behind the door centerline; if obstructed by a column, select the nearest valid root inside free space.
                    # Avoids starting from the room centroid or picking an arbitrary equidistant corner that induces artificial detours.
                    reference = Point(world((lower + upper) / 2, v0 + sign * depth))
                    inside = nearest_points(sorted(ends, key=lambda p: (p.distance(reference), p.bounds))[0], reference)[0]
                    try:
                        points = self._mesh_path(component, outside, inside)
                    except (RuntimeError, GEOSException):
                        unknown = True
                        continue
                    crossing = LineString(points)
                    clearance = self._clearance(crossing, local_floor)
                    if clearance < self.r:
                        unknown = True
                        continue
                    if self.pass_uncertainties:
                        return dict(result, reason="input_uncertainty_prevents_entry_certification", uncertainties=self.pass_uncertainties)
                    return dict(result, status="pass", reason="actual_entry_crossing_certified", point=_xy(inside),
                                crossing_path=[_xy(p) for p in points], minimum_clearance_m=clearance,
                                local_exterior_patch_only=True, path_role="feasible_witness_not_proven_shortest")
        uncertain = unknown or bool(self.fail_uncertainties)
        return dict(result, status="unknown" if uncertain else "fail",
                    reason=("entry_local_aperture_interaction_unresolved" if interactions
                            else "entry_clearance_uncertain" if uncertain else "entry_cannot_admit_agent"),
                    nearby_source_apertures=interactions)

    def _component(self, domain, start, end):
        return next((p for p in _parts(domain) if p.covers(start) and p.covers(end)), None)

    def entry_with_forbidden(self, forbidden_ids):
        """Independent life tasks must also avoid forbidden spaces during the initial entry crossing."""
        if not self.entry_result.get('entry_system_evidence'):return self.entry_result
        if not hasattr(self,'_entry_constraints'):self._entry_constraints={}
        key=tuple(sorted(set(forbidden_ids)))
        if key not in self._entry_constraints:
            from .entry_access import resolve
            self._entry_constraints[key]=resolve(self,dict(id='entry',status='unknown',
                reason='constrained_primary_entry_not_certified',opening_id=self.entry_result['opening_id']),key)
        return self._entry_constraints[key]

    def _mesh_path(self, component, start, end):
        """Complete triangulation traversal; adjacency requires a positive-length shared edge so point contacts never leak through walls."""
        key = component.wkb_hex
        if key not in self._meshes:
            triangles = _parts(constrained_delaunay_triangles(component))
            if len(triangles) > self.max_nodes:
                raise RuntimeError("navigation_node_limit")
            edges = defaultdict(list)
            adjacency = defaultdict(list)
            for index, tri in enumerate(triangles):
                xy = list(tri.exterior.coords)
                for a, b in zip(xy, xy[1:]):
                    edges[tuple(sorted([tuple(a), tuple(b)]))].append(index)
            for edge, nodes in edges.items():
                if len(nodes) == 2 and LineString(edge).length > self.tol:
                    midpoint = LineString(edge).interpolate(.5, normalized=True)
                    a, b = nodes
                    adjacency[a].append((b, midpoint)); adjacency[b].append((a, midpoint))
            self._meshes[key] = triangles, adjacency
        triangles, adjacency = self._meshes[key]
        starts = [i for i, t in enumerate(triangles) if t.covers(start)]
        ends = {i for i, t in enumerate(triangles) if t.covers(end)}
        queue = deque(starts); previous = {i: None for i in starts}; found = None
        while queue:
            here = queue.popleft()
            if here in ends:
                found = here
                break
            for there, midpoint in adjacency[here]:
                if there not in previous:
                    previous[there] = (here, midpoint)
                    queue.append(there)
        if found is None:
            raise RuntimeError("triangulation_connectivity_not_certified")
        points = [end]; here = found
        while previous[here] is not None:
            here, midpoint = previous[here]
            points.append(midpoint)
        points.append(start); points.reverse()
        # Visibility shortcutting simplifies an existing witness route only; failure decisions never depend on shortest paths.
        result = [points[0]]; index = 0
        while index < len(points) - 1:
            nxt = len(points) - 1
            while nxt > index + 1 and not component.covers(LineString([points[index], points[nxt]])):
                nxt -= 1
            result.append(points[nxt]); index = nxt
        return result

    def query(self, start, end, forbidden_ids=()):
        forbidden_ids = tuple(sorted(set(forbidden_ids)))
        if set(forbidden_ids) - set(self.units):
            raise ValueError("Forbidden unit list references unknown unit IDs")
        self._query_count += 1
        result = dict(id="route:" + _key([list(start), list(end), forbidden_ids]), status=None, reason=None,
                      start=list(start), end=list(end), forbidden_ids=list(forbidden_ids), path=[], length=None,
                      minimum_clearance_m=None, path_role="feasible_witness_not_proven_shortest")
        result["evidence_id"] = result["id"]
        try:
            start, end = _point(start), _point(end)
            conservative, floor = self._domain(forbidden_ids, True)
            component = self._component(conservative, start, end)
            if component is not None:
                points = [start, end] if component.covers(LineString([start, end])) else self._mesh_path(component, start, end)
                path = LineString(points)
                clearance = self._clearance(path, floor)
                if clearance < self.r:
                    result.update(status="unknown", reason="swept_disk_clearance_not_certified")
                elif self.pass_uncertainties:
                    result.update(status="unknown", reason="input_uncertainty_prevents_route_certification", uncertainties=self.pass_uncertainties)
                else:
                    result.update(status="pass", reason="continuous_swept_disk_route_certified", path=[_xy(p) for p in points],
                                  length=path.length, minimum_clearance_m=clearance)
            else:
                optimistic, _ = self._domain(forbidden_ids, False)
                possible = self._component(optimistic, start, end)
                if possible is None and not self.fail_uncertainties:
                    result.update(status="fail", reason="disconnected_even_in_optimistic_clearance_domain")
                else:
                    result.update(status="unknown", reason="clearance_at_precision_limit" if possible is not None else "incomplete_input_cannot_prove_disconnection",
                                  uncertainties=list(self.fail_uncertainties))
                    if possible is not None and not self.fail_uncertainties:
                        from .critical_clearance import certificate
                        proof = certificate(self, forbidden_ids, start, end)
                        if proof is not None:
                            result.update(status="fail", reason="no_positive_clearance_route_in_certified_upper_bound",
                                          positive_clearance_certificate=proof)
        except (RuntimeError, GEOSException, ValueError) as exc:
            result.update(status="unknown", reason="navigation_computation_incomplete", detail=str(exc))
        if self.config.get("unresolved_geometry_witness") and result.get("status")=="unknown" and result.get("reason") in {"clearance_at_precision_limit","swept_disk_clearance_not_certified"}:
            from .numerical_witness import witness
            proof=witness(self,self._domain(forbidden_ids,False)[1],_point(start),_point(end))
            if proof:result.update(proof)
        self.evidence["queries"].append(result)
        return result
