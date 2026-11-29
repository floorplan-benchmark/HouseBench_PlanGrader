"""Shared metric contributions: CP-SAT matching objective and requirement-satisfaction scoring use the exact same model-agnostic formulas."""
from collections import defaultdict
from itertools import combinations
import math

from .connections import connection_score, observed_connections
from .contracts import adjacency_modes, apply_area_ranges, requirements, indexed, check_coordinates, room_frame
from .geometry_rules import (require, geometry, finite, PROFILE, reference_bounds,
                             absolute, relative, adjacent, validate_bounds)
from .spatial_validity import check as check_spatial_validity

# Net rooms are obtained by subtracting walls from centerline rooms; only floating-point boolean residue is tolerated.
CENTERLINE_CONTAINMENT_M2 = 1e-8


class RoomContext:
    def __init__(self, req, gen, area_ranges=None, *, build_adjacency=True, spatial_context=None, validity_config=None):
        self.req = apply_area_ranges(req, area_ranges)
        (self.rooms, self.areas, self.positions, self.rels, self.edges,
         self.outline, self.entrance, self.enabled) = requirements(self.req, allow_no_metrics=True)
        require(isinstance(gen, dict) and gen.get('schema') == 'd1_generated/2.0', 'Generated layout must be a d1_generated/2.0 object')
        require(self.req.get('case_id') and self.req['case_id'] == gen.get('case_id'), 'case_id mismatch between requirements and generated layout')
        self.frame, generated_area_basis = room_frame(self.req, gen, self.enabled)
        check_coordinates(self.req, gen, self.enabled, generated_area_basis)
        require('rooms' in gen, 'Unified preprocessing requires an explicit rooms field; use [] when no rooms were generated', code='needs_data')
        self.generated = indexed(gen.get('rooms', []), 'generated rooms')
        self.shapes = {}
        for j, room in self.generated.items():
            require('geometry' in room, f'Generated room {j} is missing the geometry field; use null for an explicitly empty room', code='needs_data')
            self.shapes[j] = geometry(room['geometry'], empty=True, allow_self_intersection=True)
        self.self_intersecting = {j for j,p in self.shapes.items() if not p.is_valid}
        # valid holds countable, matchable non-empty instances; self-intersecting instances still exist and are not treated as missing.
        self.valid = {j:r for j,r in self.generated.items() if not self.shapes[j].is_empty}
        self.candidates = {i:[j for j,r in self.valid.items() if r['type']==q['type']] for i,q in self.rooms.items()}
        self.rules = self.req.get('rules', {})
        if set(self.enabled) & {'O3','O4','O5'}:
            require(isinstance(self.rules, dict) and self.rules.get('profile') == PROFILE, 'Task rules are missing or have an unsupported profile version', code='needs_data')
        if set(self.enabled) & {'O3','O4'}: reference_bounds(self.rules)
        self.terms = []
        # O2-O4 use the requirement-declared geometry frame; O1 counts, O5 adjacency, and validity always use net rooms.
        shapes, invalid = self.metric_geometry()
        # Self-intersecting polygons have no reliable area; never substitute signed area or repaired geometry.
        # Ratio denominators include all valid generated instances (including unmatched/extra rooms), independent of matching.
        total = math.fsum(p.area for j,p in shapes.items() if j not in invalid)
        for i, (lower, upper, reference) in self.areas.items():
            rule = self.rooms[i]['area'];mode = rule.get('mode', 'absolute')
            require(mode in {'absolute','ratio'}, 'Unknown area mode', metric='O2')
            if mode == 'ratio':
                require(rule.get('denominator') == 'sum_generated_room_areas', 'Unknown area ratio denominator', metric='O2')
                require(0 <= lower <= upper <= 1, 'Area ratio range must lie within [0, 1]', metric='O2')
            for j in self.candidates[i]:
                if j in invalid: continue
                value = shapes[j].area/total if mode=='ratio' else shapes[j].area
                self.add('O2', ((i,j),), (1-min(max(lower-value,0,value-upper)/reference,1))/len(self.areas))
        abs_cache = {}
        for i, label in self.positions.items():
            for j in self.candidates[i]:
                if j in invalid: continue
                if j not in abs_cache: abs_cache[j] = absolute(shapes[j], self.rules)
                self.add('O3', ((i,j),), float(abs_cache[j]==label)/len(self.positions))
        rel_cache = {}
        for (a,b), label in self.rels.items():
            for j in self.candidates[a]:
                for k in self.candidates[b]:
                    if j == k or j in invalid or k in invalid: continue
                    if (j,k) not in rel_cache: rel_cache[j,k] = relative(shapes[j],shapes[k],self.rules)
                    self.add('O4', ((a,j),(b,k)), float(rel_cache[j,k]==label)/len(self.rels))
        if build_adjacency and self.edges:
            possible_pairs = {tuple(sorted((j,k))) for a,b in self.edges
                              for j in self.candidates[a] for k in self.candidates[b] if j!=k}
            effective_ctx = spatial_context if spatial_context is not None else gen.get('spatial_context')
            units = [dict(id=j, geometry=room['geometry'], applicable=True) for j, room in self.generated.items()]
            report = check_spatial_validity(units, gen['coordinates'], effective_ctx, validity_config)
            invalid_ids = {uid for uid, r in report['units'].items() if r['invalid_reason']}
            active_conflict_ids = {
                uid
                for p in report['pairs']
                if p['status'] == 'conflict' and not invalid_ids.intersection(p['room_ids'])
                for uid in p['room_ids']
            }
            pair_rows = {tuple(p['room_ids']): p for p in report['pairs']}
            unknown_active_pairs = {
                p['id']
                for p in report['pairs']
                if p['status'] == 'unknown' and not invalid_ids.intersection(p['room_ids'])
            }
            overlap_tol = report['config']['area_tolerance']
            eligible_pairs = set()
            for pair in sorted(possible_pairs):
                if (invalid_ids | active_conflict_ids).intersection(pair):
                    continue
                if pair_rows[pair]['status'] == 'not_comparable':
                    continue
                states = [report['units'][pair[0]], report['units'][pair[1]]]
                if any(s['uncertainties'] or unknown_active_pairs.intersection(s['unknown_pair_ids']) for s in states):
                    require(
                        False,
                        f'O5 spatial validity check for rooms {pair[0]}/{pair[1]} lacks required preconditions: '
                        f'{[s["uncertainties"] for s in states]}',
                        code='scoring_precondition_failed',
                        metric='O5',
                    )
                eligible_pairs.add(pair)
            blockers = {
                pair: {
                    k
                    for k in self.generated
                    if k not in pair
                    and k not in invalid_ids
                    and all(pair_rows[tuple(sorted((k, j)))]['status'] != 'not_comparable' for j in pair)
                }
                for pair in eligible_pairs
            }
            adjacency = self.adjacency_values(gen, eligible_pairs, overlap_tol, blocker_ids_by_pair=blockers)
            modes = adjacency_modes(self.req, self.edges)
            typed_pairs = {
                tuple(sorted((j, k)))
                for a, b in self.edges
                if modes.get(tuple(sorted((a, b))), 'spatial') != 'spatial'
                for j in self.candidates[a]
                for k in self.candidates[b]
                if j != k and tuple(sorted((j, k))) in eligible_pairs
            }
            observations, completeness = ({}, None)
            if typed_pairs:
                observations, completeness = observed_connections(gen, self.shapes, invalid_ids | active_conflict_ids, typed_pairs)
            for a, b in sorted(self.edges):
                mode = modes.get(tuple(sorted((a, b))), 'spatial')
                for j in self.candidates[a]:
                    for k in self.candidates[b]:
                        if j == k:
                            continue
                        pair = tuple(sorted((j, k)))
                        if pair not in eligible_pairs:
                            continue
                        spatial = bool(adjacency.get(pair, False))
                        if mode == 'spatial':
                            score_val = float(spatial)
                        else:
                            score_val = float(connection_score(mode, spatial, observations[pair], completeness))
                        self.add('O5', ((a, j), (b, k)), score_val / len(self.edges))

    def metric_geometry(self):
        """Return geometry mapping for O2-O4 and invalid room IDs scored as zero; centerline rooms must come from the same layout and contain net rooms."""
        if self.frame == 'net_room' or not set(self.enabled) & {'O2','O3','O4'}:
            return self.shapes, set(self.self_intersecting)
        shapes, invalid = {}, set(self.self_intersecting)
        for j, room in self.generated.items():
            net = self.shapes[j]
            if net.is_empty:
                shapes[j] = net; continue
            require('centerline_geometry' in room, f'Generated room {j} is missing centerline_geometry', code='needs_data')
            line = geometry(room['centerline_geometry'], empty=True, allow_self_intersection=True)
            require(not line.is_empty, f'Generated room {j} has non-empty net geometry but empty centerline_geometry', code='needs_data')
            shapes[j] = line
            if not line.is_valid: invalid.add(j)
            elif net.is_valid:
                require(net.difference(line).area <= CENTERLINE_CONTAINMENT_M2, f'Generated room {j} net geometry extends outside centerline_geometry')
        return shapes, invalid

    def add(self, metric, assignments, value):
        if value > 0: self.terms.append((metric, assignments, value))

    def adjacency_values(self, gen, possible_pairs,overlap_area_tolerance=0., *, blocker_ids_by_pair=None):
        if not possible_pairs: return {}
        result = {pair:False for pair in possible_pairs}
        possible_pairs = {pair for pair in possible_pairs if not self.self_intersecting.intersection(pair)}
        if not possible_pairs: return result
        context = gen.get('adjacency_context', {})
        require(isinstance(context, dict) and context.get('bounds_mode') in {'room_geometry','provided'}
                and context.get('walls_status') in {'none','provided'},
                'Adjacency requires explicit bounds_mode and walls_status in adjacency_context', code='needs_data', metric='O5')
        walls = gen.get('walls', [])
        require(isinstance(walls,list), 'walls must be a list', metric='O5')
        if context['walls_status']=='provided': require('walls' in gen,'walls_status=provided requires a walls field',code='needs_data',metric='O5')
        else: require(not walls,'walls_status=none conflicts with non-empty walls',metric='O5')
        for wall in walls:
            require(isinstance(wall,dict),'Each wall entry must be an object',metric='O5')
            ids=wall.get('room_ids',[])
            require(isinstance(ids,list) and len(ids)==2 and ids[0]!=ids[1] and all(i in self.generated for i in ids),'Wall must reference two distinct known generated rooms',metric='O5')
            require(finite(wall.get('thickness',0)) and wall.get('thickness',0)>=0,'Wall thickness must be finite and non-negative',metric='O5')
            geometry(dict(type='LineString',coordinates=[wall.get('start'),wall.get('end')]),'line')
        bounds={}
        for j in {i for pair in possible_pairs for i in pair}:
            if context['bounds_mode']=='provided':
                require('bounds_geometry' in self.generated[j],'Missing bounds_geometry for bounds_mode=provided',code='needs_data',metric='O5')
                bounds[j]=geometry(self.generated[j]['bounds_geometry'])
                validate_bounds(self.shapes[j],bounds[j],[w for w in walls if j in w['room_ids']])
            else: bounds[j]=self.shapes[j]
        result.update({(i,j):adjacent(self.shapes[i],self.shapes[j],bounds[i],bounds[j],
                              [w for w in walls if set(w['room_ids'])=={i,j}],
                              other_rooms=[p for k,p in self.shapes.items() if k not in {i,j} and k not in self.self_intersecting
                                           and (blocker_ids_by_pair is None or k in blocker_ids_by_pair[(i,j)])],
                              bounds_validated=True,overlap_area_tolerance=overlap_area_tolerance) for i,j in sorted(possible_pairs)})
        return result

    def scores(self, links):
        values = defaultdict(list)
        for metric, assignments, value in self.terms:
            if all(links[i]==j for i,j in assignments): values[metric].append(value)
        return {k:math.fsum(values[k]) for k in self.enabled if k in {'O2','O3','O4','O5'}}
