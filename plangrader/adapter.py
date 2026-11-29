"""Adapter between clean submission/dataset JSON schemas and PlanGrader internals.

Supports:
- HouseBench website submission format (``generated.json`` + ``task.json``)
- Generic vector floor plan layouts from any generator or custom export
- Standalone evaluation without a task brief (D3-D6) or without ground truth (D2-D6)
- Optional ground-truth evaluation (D1) when user-supplied GT JSON is provided
- Native internal evaluator contracts (``d1_requirements/2.0``, ``d1_generated/2.0``,
  ``gt_reference/1.0``) passed through directly
"""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
from typing import Any

from shapely.geometry import LineString, MultiPolygon, Point, Polygon, mapping, shape
from shapely.ops import unary_union

from preprocessing.aperture_interfaces import validate_aperture
from preprocessing.frozen import digest, input_digests, seal
from preprocessing.geometry_rules import ABSOLUTE, EvaluationError, GEOMETRY_VERSION, PROFILE, RELATIVE, finite

_SIMILARITY_SEMANTICS_PATH = Path(__file__).resolve().parents[1] / "preprocessing" / "similarity_semantics.json"
_SIMILARITY_ALIASES: dict[str, str] = {}
if _SIMILARITY_SEMANTICS_PATH.is_file():
    _SIMILARITY_ALIASES = json.loads(_SIMILARITY_SEMANTICS_PATH.read_text(encoding="utf-8")).get("aliases", {})

# Canonical room type mapping compatible across D1, D2, D3, D4, D5, D6, and dwelling_integrity.
_CANONICAL_TYPE_BY_KEY: dict[str, str] = {
    "living": "LivingRoom",
    "livingroom": "LivingRoom",
    "lounge": "LivingRoom",
    "familyroom": "LivingRoom",
    "bedroom": "Bedroom",
    "masterroom": "Bedroom",
    "masterbedroom": "Bedroom",
    "secondroom": "Bedroom",
    "guestroom": "Bedroom",
    "childroom": "Bedroom",
    "commonroom": "Bedroom",
    "kitchen": "Kitchen",
    "cooking": "Kitchen",
    "kitchenopen": "Kitchen",
    "kitchenkitchenette": "Kitchen",
    "kitchenette": "Kitchen",
    "bathroom": "Bathroom",
    "bath": "Bathroom",
    "bathshower": "Bathroom",
    "toilet": "Bathroom",
    "wc": "Bathroom",
    "washroom": "Bathroom",
    "dining": "DiningRoom",
    "diningroom": "DiningRoom",
    "alcove": "DiningRoom",
    "balcony": "Balcony",
    "terrace": "Balcony",
    "study": "StudyRoom",
    "studyroom": "StudyRoom",
    "office": "StudyRoom",
    "storage": "Storage",
    "closet": "Storage",
    "closetwalkin": "Storage",
    "walkin": "Storage",
    "wallin": "Storage",
    "utility": "Utility",
    "equipment": "Utility",
    "technical": "Utility",
    "technicalroom": "Utility",
    "corridor": "Corridor",
    "hallway": "Corridor",
    "hall": "Corridor",
    "entrance": "Entrance",
    "entry": "Entrance",
    "entrylobby": "Entrance",
    "foyer": "Entrance",
    "laundry": "Laundry",
    "laundryroom": "Laundry",
    "livingdining": "living_dining",
    "livingdiningkitchen": "LDK",
    "ldk": "LDK",
    "livingkitchen": "living_kitchen",
}

_SIMILARITY_FALLBACK_BY_CANONICAL: dict[str, str] = {
    "LivingRoom": "living",
    "Bedroom": "bedroom",
    "Kitchen": "kitchen",
    "Bathroom": "bathroom",
    "DiningRoom": "dining",
    "Balcony": "balcony",
    "StudyRoom": "study",
    "Storage": "storage",
    "Utility": "storage",
    "Corridor": "corridor",
    "Entrance": "corridor",
    "Laundry": "laundry",
    "living_dining": "living_dining",
    "LDK": "living_dining_kitchen",
    "living_kitchen": "living_dining_kitchen",
    "unknown": "unknown",
}

_OUTLINE_TASK_FIELDS: frozenset[str] = frozenset({"outline", "entrance"})
_ROOM_AND_RELATION_TASK_FIELDS: frozenset[str] = frozenset(
    {
        "rooms",
        "room_counts",
        "room_areas",
        "areas",
        "absolute_position",
        "absolute",
        "relative_positions",
        "relative",
        "relations",
        "adjacent",
        "spatial_adjacent",
        "adjacency_edges",
        "door_connections",
        "open_connections",
    }
)
_RECOGNIZED_TASK_FIELDS: frozenset[str] = _OUTLINE_TASK_FIELDS | _ROOM_AND_RELATION_TASK_FIELDS
_VALID_INPUT_CONDITIONS: frozenset[str] = frozenset(
    {
        "board1_graph_only",
        "board2_outline_only",
        "board3_outline_and_rooms",
    }
)

_VALID_ADJACENCY_MODES = {"spatial", "door", "open", "door_or_open", "door_and_open", "adjacent_without_door"}
_EPS = 1e-7
_MAX_WALL_DEPTH_M = 0.65


def _compact_key(value: Any) -> str:
    return "".join(ch for ch in str(value or "").strip().casefold() if ch not in " _-/")


def normalize_room_type(value: Any) -> str:
    """Normalize a room function label to the canonical PlanGrader vocabulary.

    Unrecognized or generic labels (e.g., ``Other``, ``Unknown``) are mapped to
    ``"unknown"``, which is penalized consistently across dimensions without failing.
    """
    key = _compact_key(value)
    if not key:
        return "unknown"
    return _CANONICAL_TYPE_BY_KEY.get(key, "unknown")


def to_similarity_type(value: Any, *, allow_unknown: bool = True) -> str:
    """Map a room type to D1's frozen 12-class common semantic palette."""
    raw = str(value or "").strip().casefold()
    if raw in _SIMILARITY_ALIASES:
        mapped = _SIMILARITY_ALIASES[raw]
    else:
        canonical = normalize_room_type(value)
        mapped = _SIMILARITY_FALLBACK_BY_CANONICAL.get(canonical, "unknown")
    if mapped == "unknown" and not allow_unknown:
        raise EvaluationError(f"Ground-truth room type {value!r} cannot be mapped to D1 semantic palette")
    return mapped


def _polygon_parts(geom) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    return [part for sub in getattr(geom, "geoms", ()) for part in _polygon_parts(sub)]


def _extract_geojson(value: Any) -> dict | None:
    if value is None:
        return None
    if isinstance(value, dict):
        if "type" in value and "coordinates" in value:
            return deepcopy(value)
        if isinstance(value.get("geometry"), dict):
            return deepcopy(value["geometry"])
    return None


def _safe_shape(geojson: dict | None):
    if geojson is None:
        return Polygon()
    try:
        return shape(geojson)
    except Exception as exc:
        raise EvaluationError(f"Invalid GeoJSON geometry: {exc}", code="invalid_input") from exc


def _validate_2d_point(pt: Any, label: str) -> list[float]:
    if not (isinstance(pt, (list, tuple)) and len(pt) == 2 and all(finite(v) for v in pt)):
        raise EvaluationError(f"{label} must be a finite 2D coordinate pair")
    return [float(pt[0]), float(pt[1])]


def _validate_2d_segment(seg: Any, label: str) -> list[list[float]]:
    if not (isinstance(seg, (list, tuple)) and len(seg) == 2):
        raise EvaluationError(f"{label} must be a 2-point segment [[x0, y0], [x1, y1]]")
    p0 = _validate_2d_point(seg[0], f"{label}[0]")
    p1 = _validate_2d_point(seg[1], f"{label}[1]")
    if math.hypot(p1[0] - p0[0], p1[1] - p0[1]) <= _EPS:
        raise EvaluationError(f"{label} must have positive non-zero length")
    return [p0, p1]


def _validate_raw_coords(raw: dict, label: str) -> None:
    """Validate explicit coordinate conventions independently on each input document."""
    if not raw:
        return
    if "unit" in raw and raw["unit"] != "m":
        raise EvaluationError(f"{label} coordinates.unit must be 'm' (got {raw['unit']!r})", code="invalid_input")
    if "x" in raw and raw["x"] != "right":
        raise EvaluationError(f"{label} coordinates.x must be 'right' (got {raw['x']!r})", code="invalid_input")
    if "y" in raw and raw["y"] != "down":
        raise EvaluationError(f"{label} coordinates.y must be 'down' (got {raw['y']!r})", code="invalid_input")


def _validate_entrance_alignment(
    ent_seg: list[list[float]],
    op_seg: list[list[float]],
    *,
    max_perp: float = 0.02,
) -> None:
    """Ensure entrance.segment refers to the same doorway as its referenced entry opening."""
    ex0, ey0 = ent_seg[0]
    ex1, ey1 = ent_seg[1]
    ox0, oy0 = op_seg[0]
    ox1, oy1 = op_seg[1]
    elen = math.hypot(ex1 - ex0, ey1 - ey0)
    olen = math.hypot(ox1 - ox0, oy1 - oy0)
    if abs(elen - olen) > 0.02:
        raise EvaluationError(
            f"entrance.segment length ({elen:.4f} m) conflicts with referenced entry opening length ({olen:.4f} m)"
        )
    eux, euy = (ex1 - ex0) / elen, (ey1 - ey0) / elen
    oux, ouy = (ox1 - ox0) / olen, (oy1 - oy0) / olen
    if abs(eux * oux + euy * ouy) < 0.99:
        raise EvaluationError("entrance.segment orientation conflicts with referenced entry opening")
    emx, emy = 0.5 * (ex0 + ex1), 0.5 * (ey0 + ey1)
    omx, omy = 0.5 * (ox0 + ox1), 0.5 * (oy0 + oy1)
    dx, dy = emx - omx, emy - omy
    along = abs(dx * oux + dy * ouy)
    perp = abs(-dx * ouy + dy * oux)
    if along > 0.05 or perp > max_perp:
        raise EvaluationError(
            f"entrance.segment position conflicts with referenced entry opening (along={along:.4f} m, perp={perp:.4f} m)"
        )


def _resolve_board_task_fields(
    input_condition: str | None,
    used_task_fields: list[str] | set[str] | None,
) -> set[str] | None:
    """Validate input_condition and used_task_fields uniformly across all entry points."""
    if input_condition is not None and input_condition not in _VALID_INPUT_CONDITIONS:
        raise EvaluationError(
            f"Unsupported input_condition {input_condition!r}; expected one of {sorted(_VALID_INPUT_CONDITIONS)}"
        )

    active_fields: set[str] | None = None
    ordered_fields: list[str] | None = None
    if used_task_fields is not None:
        if not isinstance(used_task_fields, (list, tuple, set, frozenset)):
            raise EvaluationError("'used_task_fields' must be a list or set of field names")
        cleaned_fields: set[str] = set()
        cleaned_list: list[str] = []
        for idx, raw_field in enumerate(used_task_fields):
            if not isinstance(raw_field, str) or not raw_field.strip():
                raise EvaluationError(f"used_task_fields[{idx}] must be a non-empty string")
            item = raw_field.strip()
            if item in cleaned_fields:
                raise EvaluationError(f"Duplicate entry {item!r} in used_task_fields")
            cleaned_fields.add(item)
            cleaned_list.append(item)
        unknown = sorted(cleaned_fields - _RECOGNIZED_TASK_FIELDS)
        if unknown:
            raise EvaluationError(
                f"Unknown field(s) in used_task_fields: {unknown}; "
                f"recognized fields are {sorted(_RECOGNIZED_TASK_FIELDS)}"
            )
        active_fields = cleaned_fields
        if isinstance(used_task_fields, (list, tuple)):
            ordered_fields = cleaned_list

    if input_condition == "board2_outline_only":
        if active_fields is not None:
            if not active_fields:
                raise EvaluationError(
                    "input_condition='board2_outline_only' cannot use an empty used_task_fields list; "
                    "omit it or pass ['outline', 'entrance']"
                )
            disallowed = sorted(active_fields - _OUTLINE_TASK_FIELDS)
            if disallowed:
                raise EvaluationError(
                    "input_condition='board2_outline_only' evaluates outline and entrance only; "
                    f"disallowed used_task_fields: {disallowed}"
                )
            if active_fields != _OUTLINE_TASK_FIELDS or (
                ordered_fields is not None and ordered_fields != ["outline", "entrance"]
            ):
                raise EvaluationError(
                    "input_condition='board2_outline_only' evaluates both 'outline' and 'entrance'; "
                    "when declaring used_task_fields explicitly, pass ['outline', 'entrance']"
                )
        active_fields = set(_OUTLINE_TASK_FIELDS)
    elif input_condition == "board1_graph_only":
        if not active_fields:
            raise EvaluationError(
                "input_condition='board1_graph_only' requires a non-empty 'used_task_fields' list "
                "(e.g. ['room_counts', 'relations', 'relative_positions'])"
            )
        disallowed = sorted(active_fields & _OUTLINE_TASK_FIELDS)
        if disallowed:
            raise EvaluationError(
                f"input_condition='board1_graph_only' does not permit exterior outline/entrance fields: {disallowed}"
            )
        if not (active_fields & _ROOM_AND_RELATION_TASK_FIELDS):
            raise EvaluationError(
                "input_condition='board1_graph_only' requires at least one recognized room or relation field in used_task_fields"
            )
    elif input_condition == "board3_outline_and_rooms":
        if not active_fields:
            raise EvaluationError(
                "input_condition='board3_outline_and_rooms' requires a non-empty 'used_task_fields' list "
                "(e.g. ['outline', 'entrance', 'rooms', 'room_counts', 'relations', 'relative_positions'])"
            )
        if "outline" not in active_fields:
            raise EvaluationError(
                "input_condition='board3_outline_and_rooms' requires 'outline' in used_task_fields "
                "(use 'board1_graph_only' for no-outline models)"
            )
        if not (active_fields & _ROOM_AND_RELATION_TASK_FIELDS):
            raise EvaluationError(
                "input_condition='board3_outline_and_rooms' requires at least one room or relation field in used_task_fields "
                "(use 'board2_outline_only' for outline+entrance-only models)"
            )

    return active_fields


def _check_optional_id_consistency(primary_id: str | None, other_id: str | None, other_label: str) -> None:
    if primary_id and other_id and primary_id != other_id:
        raise EvaluationError(
            f"{other_label} identifier {other_id!r} conflicts with generated case_id {primary_id!r}",
            code="invalid_input",
        )


def _check_optional_coord_consistency(gen_raw: dict, other_raw: dict, other_label: str) -> None:
    for key in ("frame_id", "unit", "x", "y", "scale_basis"):
        gv = gen_raw.get(key)
        ov = other_raw.get(key)
        if gv is not None and ov is not None and gv != ov:
            raise EvaluationError(
                f"{other_label} coordinates.{key} ({ov!r}) conflicts with generated coordinates.{key} ({gv!r})",
                code="invalid_input",
            )


def _infer_opening_category(gen_doc: dict, *, manifest_opening_category: Any = None) -> str:
    raw_openings = gen_doc.get("openings")
    if raw_openings is not None and not isinstance(raw_openings, list):
        raise EvaluationError("generated.json 'openings' must be a list when provided")
    openings = raw_openings or []

    explicit_cat = gen_doc.get("opening_category") if "opening_category" in gen_doc else None
    if manifest_opening_category is not None:
        if not isinstance(manifest_opening_category, str) or manifest_opening_category not in {"none", "doors", "doors_windows"}:
            raise EvaluationError(
                f"Unsupported manifest opening_category {manifest_opening_category!r}; expected 'none', 'doors', or 'doors_windows'"
            )
        if explicit_cat is not None and explicit_cat != manifest_opening_category:
            raise EvaluationError(
                f"opening_category {explicit_cat!r} conflicts with manifest opening_category {manifest_opening_category!r}"
            )
        cat = manifest_opening_category
    elif explicit_cat is not None:
        if not isinstance(explicit_cat, str) or explicit_cat not in {"none", "doors", "doors_windows"}:
            raise EvaluationError(
                f"Unsupported opening_category {explicit_cat!r}; expected 'none', 'doors', or 'doors_windows'"
            )
        cat = explicit_cat
    else:
        if not openings:
            return "none"
        has_window = any(isinstance(o, dict) and o.get("kind") == "window" for o in openings)
        return "doors_windows" if has_window else "doors"

    if cat == "none" and openings:
        raise EvaluationError(
            f"opening_category='none' conflicts with {len(openings)} declared opening(s) in 'openings'"
        )
    if cat == "doors" and any(isinstance(o, dict) and o.get("kind") == "window" for o in openings):
        raise EvaluationError(
            "opening_category='doors' conflicts with window opening(s) in 'openings'"
        )
    return cat


def _normalize_coordinates(gen_doc: dict, case_id: str, frame_id: str | None = None) -> dict:
    raw = gen_doc.get("coordinates")
    if raw is not None and not isinstance(raw, dict):
        raise EvaluationError("generated.json 'coordinates' must be an object")
    raw = raw or {}
    unit = raw.get("unit", "m")
    x_dir = raw.get("x", "right")
    y_dir = raw.get("y", "down")
    area_basis = raw.get("area_basis")
    if area_basis is not None and area_basis not in {"net_room_interior", "wall_centerline"}:
        raise EvaluationError(
            f"Unsupported coordinates.area_basis {area_basis!r}; expected 'net_room_interior' or 'wall_centerline'"
        )
    if area_basis is None:
        area_basis = "net_room_interior" if _extract_geojson(gen_doc.get("wall_occupancy")) else "wall_centerline"
    return {
        "frame_id": raw.get("frame_id") or frame_id or f"{case_id}:frame",
        "unit": unit,
        "x": x_dir,
        "y": y_dir,
        "scale_basis": raw.get("scale_basis") or "metric_coordinates",
        "area_basis": area_basis,
    }


def _filter_interior_walls(walls: Any, valid_room_ids: set[str]) -> list[dict]:
    """Validate wall records and retain 2-room interior walls using ``thickness``."""
    if walls is None:
        return []
    if not isinstance(walls, list):
        raise EvaluationError("'walls' must be a list when provided")
    out: list[dict] = []
    seen_ids: set[str] = set()
    for idx, wall in enumerate(walls):
        if not isinstance(wall, dict):
            raise EvaluationError(f"walls[{idx}] must be an object")
        rids = wall.get("room_ids")
        if not isinstance(rids, list) or not all(isinstance(r, str) and r for r in rids):
            raise EvaluationError(f"walls[{idx}].room_ids must be a list of non-empty strings")
        unknown_rids = [r for r in rids if r not in valid_room_ids]
        if unknown_rids:
            raise EvaluationError(f"walls[{idx}] references unknown room_ids: {unknown_rids}")
        start = _validate_2d_point(wall.get("start"), f"walls[{idx}].start")
        end = _validate_2d_point(wall.get("end"), f"walls[{idx}].end")
        thickness = wall.get("thickness")
        if thickness is None:
            thickness = wall.get("thickness_m", 0.0)
        if not finite(thickness) or thickness < 0:
            raise EvaluationError(f"walls[{idx}] has invalid thickness {thickness!r}")
        wid = str(wall.get("id") or f"wall_{idx + 1}")
        if wid in seen_ids:
            raise EvaluationError(f"Duplicate wall id: {wid!r}")
        seen_ids.add(wid)
        # Only 2-room distinct interior wall segments enter interior adjacency walls;
        # valid 0/1-room exterior wall entries are allowed in raw input without failing.
        if len(rids) != 2 or rids[0] == rids[1]:
            continue
        if math.hypot(end[0] - start[0], end[1] - start[1]) <= _EPS:
            raise EvaluationError(f"walls[{idx}] ({wid}) has zero length")
        out.append(
            {
                "id": wid,
                "room_ids": [rids[0], rids[1]],
                "start": start,
                "end": end,
                "thickness": float(thickness),
            }
        )
    return out


def _ring_segments(geom) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    segs = []
    for poly in _polygon_parts(geom):
        simple = poly.simplify(0)
        for ring in [simple.exterior, *simple.interiors]:
            coords = list(ring.coords)
            for a, b in zip(coords, coords[1:]):
                if math.hypot(b[0] - a[0], b[1] - a[1]) > 1e-10:
                    segs.append(((float(a[0]), float(a[1])), (float(b[0]), float(b[1]))))
    return segs


def build_aperture_for_opening(
    opening: dict,
    room_shapes: dict[str, Polygon],
    wall_occ: Polygon | MultiPolygon | None,
    all_rooms_union,
) -> dict | None:
    """Derive a validated ``wall_aperture/1.0`` through-wall cut when ``wall_occ`` separates spaces.

    Returns ``None`` for thin-wall / zero-thickness boundary openings (handled directly
    by D5/D6 boundary matching) or when an opening already lies directly on a room face.
    """
    if opening.get("aperture") is not None:
        return deepcopy(opening["aperture"])
    if wall_occ is None or wall_occ.is_empty:
        return None
    seg = opening.get("segment")
    if not isinstance(seg, (list, tuple)) or len(seg) != 2:
        return None
    axis = LineString(seg)
    length = axis.length
    if length <= 1e-6:
        return None
    if not wall_occ.buffer(1e-5).covers(axis):
        return None

    x0, y0 = float(seg[0][0]), float(seg[0][1])
    x1, y1 = float(seg[1][0]), float(seg[1][1])
    ux, uy = (x1 - x0) / length, (y1 - y0) / length
    nx, ny = -uy, ux

    def project(pt: tuple[float, float]) -> tuple[float, float]:
        dx, dy = pt[0] - x0, pt[1] - y0
        return dx * ux + dy * uy, dx * nx + dy * ny

    def world(t: float, v: float) -> list[float]:
        return [x0 + t * ux + v * nx, y0 + t * uy + v * ny]

    valid_rooms = {
        rid: poly
        for rid, poly in room_shapes.items()
        if poly is not None and not poly.is_empty and poly.is_valid
    }
    declared = [str(rid) for rid in opening.get("room_ids", []) if str(rid) in valid_rooms]
    if not declared:
        return None

    role = opening.get("role", "interior")
    probe_eps = 1e-4

    # Candidate parallel faces on each normal side: (lo, hi, v_mid, kind, room_id_or_None, t0, v0, t1, v1).
    side_faces: dict[int, list[tuple]] = {-1: [], 1: []}

    def _v_at(face_spec: tuple, t: float) -> float:
        _, _, v_mid, _, _, t0, v0, t1, v1 = face_spec
        dt = t1 - t0
        if abs(dt) <= 1e-12:
            return v_mid
        return v0 + (v1 - v0) * ((t - t0) / dt)

    for rid in declared:
        poly = valid_rooms[rid]
        for a, b in _ring_segments(poly):
            t0, v0 = project(a)
            t1, v1 = project(b)
            if abs(v1 - v0) > 5e-6:
                continue
            lo, hi = max(0.0, min(t0, t1)), min(length, max(t0, t1))
            if hi - lo <= 1e-6:
                continue
            v = 0.5 * (v0 + v1)
            if abs(v) > _MAX_WALL_DEPTH_M:
                continue
            mid = 0.5 * (lo + hi)
            v_mid_pt = v0 + (v1 - v0) * ((mid - t0) / (t1 - t0)) if abs(t1 - t0) > 1e-12 else v
            if v_mid_pt > 1e-7:
                if poly.contains(Point(world(mid, v_mid_pt + probe_eps))):
                    side_faces[1].append((lo, hi, v_mid_pt, "rooms", rid, t0, v0, t1, v1))
            elif v_mid_pt < -1e-7:
                if poly.contains(Point(world(mid, v_mid_pt - probe_eps))):
                    side_faces[-1].append((lo, hi, v_mid_pt, "rooms", rid, t0, v0, t1, v1))
            else:
                if poly.contains(Point(world(mid, probe_eps))):
                    side_faces[1].append((lo, hi, v_mid_pt, "rooms", rid, t0, v0, t1, v1))
                elif poly.contains(Point(world(mid, -probe_eps))):
                    side_faces[-1].append((lo, hi, v_mid_pt, "rooms", rid, t0, v0, t1, v1))

    needs_exterior = role in {"entry", "exterior"} or len(declared) == 1
    if needs_exterior:
        occupied_union = unary_union([g for g in (wall_occ, all_rooms_union) if g is not None and not g.is_empty])
        for a, b in _ring_segments(wall_occ):
            t0, v0 = project(a)
            t1, v1 = project(b)
            if abs(v1 - v0) > 5e-6:
                continue
            lo, hi = max(0.0, min(t0, t1)), min(length, max(t0, t1))
            if hi - lo <= 1e-6:
                continue
            v = 0.5 * (v0 + v1)
            if abs(v) > _MAX_WALL_DEPTH_M:
                continue
            mid = 0.5 * (lo + hi)
            v_mid_pt = v0 + (v1 - v0) * ((mid - t0) / (t1 - t0)) if abs(t1 - t0) > 1e-12 else v
            for sgn in (-1, 1):
                if sgn == 1 and v_mid_pt < -1e-7:
                    continue
                if sgn == -1 and v_mid_pt > 1e-7:
                    continue
                outside_pt = Point(world(mid, v_mid_pt + sgn * probe_eps))
                inside_pt = Point(world(mid, v_mid_pt - sgn * probe_eps))
                if not occupied_union.covers(outside_pt) and wall_occ.buffer(1e-6).covers(inside_pt):
                    side_faces[sgn].append((lo, hi, v_mid_pt, "exterior", None, t0, v0, t1, v1))

    if not side_faces[-1] or not side_faces[1]:
        return None

    knots = {0.0, length}
    for sgn in (-1, 1):
        for lo, hi, *_ in side_faces[sgn]:
            knots.add(lo)
            knots.add(hi)
    ordered_knots = sorted(knots)

    def _pick_best(sgn: int, lo: float, hi: float):
        matches = [f for f in side_faces[sgn] if f[0] <= lo + 1e-7 and f[1] >= hi - 1e-7]
        if not matches:
            return None
        matches.sort(key=lambda f: (abs(f[2]), 0 if f[3] == "rooms" else 1, f[4] or ""))
        return matches[0]

    raw_spans: list[tuple[float, float, tuple, tuple]] = []
    for a, b in zip(ordered_knots, ordered_knots[1:]):
        if b - a <= 1e-6:
            continue
        f_neg = _pick_best(-1, a, b)
        f_pos = _pick_best(1, a, b)
        if f_neg is None or f_pos is None:
            continue
        v_neg_a, v_neg_b = _v_at(f_neg, a), _v_at(f_neg, b)
        v_pos_a, v_pos_b = _v_at(f_pos, a), _v_at(f_pos, b)
        if min(v_pos_a - v_neg_a, v_pos_b - v_neg_b) <= 1e-6:
            continue
        kinds = {f_neg[3], f_pos[3]}
        if kinds == {"exterior"}:
            continue
        if role == "interior" and kinds != {"rooms"}:
            continue
        if f_neg[3] == "rooms" and f_pos[3] == "rooms" and f_neg[4] == f_pos[4]:
            continue
        cut = Polygon([world(a, v_neg_a), world(b, v_neg_b), world(b, v_pos_b), world(a, v_pos_a)])
        if not cut.is_valid or cut.area <= 1e-10:
            continue
        if any(cut.intersection(p).area >= 1e-7 for p in valid_rooms.values()):
            continue
        if not wall_occ.buffer(1e-6).covers(cut):
            continue
        raw_spans.append((a, b, f_neg, f_pos))

    if not raw_spans:
        return None

    merged: list[tuple[float, float, tuple, tuple]] = []
    for lo, hi, f_neg, f_pos in raw_spans:
        if merged:
            p_lo, p_hi, p_neg, p_pos = merged[-1]
            if (
                abs(lo - p_hi) <= 1e-7
                and abs(_v_at(f_neg, lo) - _v_at(p_neg, p_hi)) <= 1e-7
                and abs(_v_at(f_pos, lo) - _v_at(p_pos, p_hi)) <= 1e-7
                and f_neg[3] == p_neg[3]
                and f_neg[4] == p_neg[4]
                and f_pos[3] == p_pos[3]
                and f_pos[4] == p_pos[4]
            ):
                merged[-1] = (p_lo, hi, p_neg, p_pos)
                continue
        merged.append((lo, hi, f_neg, f_pos))

    def _span_payload(lo: float, hi: float, f_neg: tuple, f_pos: tuple):
        p_neg_lo, p_neg_hi = world(lo, _v_at(f_neg, lo)), world(hi, _v_at(f_neg, hi))
        p_pos_lo, p_pos_hi = world(lo, _v_at(f_pos, lo)), world(hi, _v_at(f_pos, hi))
        cut = Polygon([p_neg_lo, p_neg_hi, p_pos_hi, p_pos_lo])
        seg_neg = [p_neg_lo, p_neg_hi]
        seg_pos = [p_pos_lo, p_pos_hi]
        faces = []
        physical_faces = []
        external_face = None
        for face_spec, face_seg in ((f_neg, seg_neg), (f_pos, seg_pos)):
            if face_spec[3] == "rooms":
                faces.append({"room_id": face_spec[4], "segment": face_seg})
                physical_faces.append({"kind": "rooms", "room_ids": [face_spec[4]], "segment": face_seg})
            else:
                external_face = face_seg
                physical_faces.append({"kind": "exterior", "room_ids": [], "segment": face_seg})
        return {
            "cut": cut,
            "cut_geometry": mapping(cut),
            "faces": faces,
            "external_face": external_face,
            "physical_faces": physical_faces,
            "axis_segment": [world(lo, 0.0), world(hi, 0.0)],
            "interval_m": [float(lo), float(hi)],
            "clear_width_m": float(hi - lo),
        }

    basis = "derived_from_submitted_wall_occupancy_and_opening_axis"

    if len(merged) == 1 and abs(merged[0][0]) <= 1e-7 and abs(merged[0][1] - length) <= 1e-7:
        payload = _span_payload(0.0, length, merged[0][2], merged[0][3])
        aperture = {
            "schema": "wall_aperture/1.0",
            "basis": basis,
            "cut_geometry": payload["cut_geometry"],
            "faces": payload["faces"],
            "external_face": payload["external_face"],
            "physical_faces": payload["physical_faces"],
        }
        probe_opening = dict(opening, room_ids=sorted({f["room_id"] for f in payload["faces"]}), aperture=aperture)
        try:
            validate_aperture(probe_opening, valid_rooms, wall_occ)
            return aperture
        except Exception:
            return None

    comp_payloads = [_span_payload(lo, hi, fn, fp) for lo, hi, fn, fp in merged]
    all_hosts = sorted({f["room_id"] for c in comp_payloads for f in c["faces"]})
    if set(all_hosts) != set(declared):
        return None
    if len(merged) == 1:
        _, _, fn0, fp0 = merged[0]
        source_cut = Polygon(
            [
                world(0.0, _v_at(fn0, 0.0)),
                world(length, _v_at(fn0, length)),
                world(length, _v_at(fp0, length)),
                world(0.0, _v_at(fp0, 0.0)),
            ]
        )
    else:
        v_min = min(min(_v_at(fn, lo), _v_at(fn, hi)) for lo, hi, fn, _ in merged)
        v_max = max(max(_v_at(fp, lo), _v_at(fp, hi)) for lo, hi, _, fp in merged)
        source_cut = Polygon([world(0.0, v_min), world(length, v_min), world(length, v_max), world(0.0, v_max)])
    source_cut_json = mapping(source_cut)
    components = []
    for idx, c in enumerate(comp_payloads):
        components.append(
            {
                "id": f"C{idx + 1}",
                "interval_m": c["interval_m"],
                "axis_segment": c["axis_segment"],
                "clear_width_m": c["clear_width_m"],
                "cut_geometry": c["cut_geometry"],
                "faces": c["faces"],
                "external_face": c["external_face"],
                "physical_faces": c["physical_faces"],
            }
        )
    verified_contacts = {
        "schema": "aperture_contacts/1.0",
        "basis": basis,
        "geometry_tolerance_m": 1e-7,
        "source_cut_sha256": digest(source_cut_json),
        "source_axis_sha256": digest(opening["segment"]),
        "components": components,
        "clear_width_total_m": math.fsum(c["clear_width_m"] for c in components),
    }
    aperture = {
        "schema": "wall_aperture/1.0",
        "basis": basis,
        "cut_geometry": source_cut_json,
        "faces": [],
        "external_face": None,
        "verified_contacts": verified_contacts,
    }
    probe_opening = dict(opening, room_ids=all_hosts, aperture=aperture)
    try:
        validate_aperture(probe_opening, valid_rooms, wall_occ)
        return aperture
    except Exception:
        return None


def _adapt_openings(
    raw_openings: list[dict] | None,
    opening_category: str,
    room_shapes: dict[str, Polygon],
    wall_occ: Polygon | MultiPolygon | None,
) -> list[dict]:
    """Validate and adapt openings without silently dropping malformed or contradictory items."""
    if raw_openings is None:
        raw_openings = []
    if not isinstance(raw_openings, list):
        raise EvaluationError("'openings' must be a list when provided")
    if opening_category == "none":
        if raw_openings:
            raise EvaluationError(
                f"opening_category='none' conflicts with {len(raw_openings)} declared opening(s) in 'openings'"
            )
        return []

    valid_room_ids = set(room_shapes)
    all_rooms_union = unary_union([p for p in room_shapes.values() if p is not None and not p.is_empty and p.is_valid])
    adapted: list[dict] = []
    seen_ids: set[str] = set()
    for idx, row in enumerate(raw_openings):
        if not isinstance(row, dict):
            raise EvaluationError(f"openings[{idx}] must be an object")
        kind = row.get("kind")
        if kind not in {"door", "window", "open_passage"}:
            raise EvaluationError(
                f"openings[{idx}] has unsupported kind {kind!r}; expected 'door', 'window', or 'open_passage'"
            )
        if opening_category == "doors" and kind == "window":
            raise EvaluationError(
                f"openings[{idx}] has kind='window' which conflicts with opening_category='doors'"
            )
        oid = str(row.get("id") or f"O_{idx + 1}")
        if oid in seen_ids:
            raise EvaluationError(f"Duplicate opening id: {oid!r}")
        seen_ids.add(oid)

        raw_role = row.get("role")
        if raw_role is None:
            role = "exterior" if kind == "window" else "interior"
        elif raw_role in {"entry", "interior", "exterior"}:
            role = raw_role
        else:
            raise EvaluationError(
                f"openings[{idx}] ({oid}) has unsupported role {raw_role!r}; expected 'entry', 'interior', or 'exterior'"
            )

        clean_seg = _validate_2d_segment(row.get("segment"), f"openings[{idx}] ({oid}).segment")
        seg_len = math.hypot(clean_seg[1][0] - clean_seg[0][0], clean_seg[1][1] - clean_seg[0][1])

        width_status = row.get("width_status", "known")
        if width_status not in {"known", "unknown"}:
            raise EvaluationError(f"openings[{idx}] ({oid}) has invalid width_status {width_status!r}")
        raw_widths = [
            (k, row[k]) for k in ("effective_width", "width_m", "width") if k in row and row[k] is not None
        ]
        if width_status == "unknown":
            if raw_widths:
                raise EvaluationError(f"openings[{idx}] ({oid}) declares width_status='unknown' with non-null width")
            eff_width = None
        elif not raw_widths:
            eff_width = seg_len
        else:
            parsed_widths: list[tuple[str, float]] = []
            for wk, wv in raw_widths:
                if not finite(wv) or float(wv) <= 0:
                    raise EvaluationError(
                        f"openings[{idx}] ({oid}) has invalid {wk} {wv!r}; expected positive finite number"
                    )
                if float(wv) > seg_len + 1e-3:
                    raise EvaluationError(
                        f"openings[{idx}] ({oid}) {wk} ({wv}) exceeds segment length ({seg_len:.6f})"
                    )
                parsed_widths.append((wk, float(wv)))
            base_val = parsed_widths[0][1]
            for wk, wv in parsed_widths[1:]:
                if abs(wv - base_val) > 1e-3:
                    raise EvaluationError(
                        f"openings[{idx}] ({oid}) has conflicting width fields: {parsed_widths[0][0]}={base_val} vs {wk}={wv}"
                    )
            eff_width = seg_len if abs(base_val - seg_len) <= 1e-3 else base_val

        raw_rids = row.get("room_ids", [])
        if not isinstance(raw_rids, list) or not all(isinstance(r, str) and r for r in raw_rids):
            raise EvaluationError(f"openings[{idx}] ({oid}).room_ids must be a list of non-empty strings")
        unknown_rids = [r for r in raw_rids if r not in valid_room_ids]
        if unknown_rids:
            raise EvaluationError(f"openings[{idx}] ({oid}) references unknown room_ids: {unknown_rids}")

        entry: dict[str, Any] = {
            "id": oid,
            "kind": kind,
            "role": role,
            "room_ids": list(raw_rids),
            "segment": clean_seg,
            "width_status": width_status,
            "effective_width": eff_width,
            "basis": row.get("basis") or "submitted_generated_json",
        }
        for optional_key in (
            "operability",
            "opening_fraction",
            "sill_m",
            "head_m",
            "vertical_basis",
            "effective_openable_area_m2",
            "openable_area_basis",
            "glazed",
            "geometry_validity",
            "connectivity_status",
            "native_geometry",
            "aperture",
        ):
            if optional_key in row:
                entry[optional_key] = deepcopy(row[optional_key])

        aperture = build_aperture_for_opening(entry, room_shapes, wall_occ, all_rooms_union)
        if aperture is not None:
            entry["aperture"] = aperture
            if not aperture.get("verified_contacts"):
                entry["room_ids"] = sorted({f["room_id"] for f in aperture.get("faces", [])})
        elif entry["width_status"] == "known" and abs(float(entry["effective_width"]) - seg_len) > 1e-3:
            raise EvaluationError(
                f"openings[{idx}] ({oid}) zero-thickness line opening width ({entry['effective_width']}) "
                f"must match segment length ({seg_len:.6f})"
            )
        adapted.append(entry)
    return adapted


def _derive_centerline_geometries(
    room_shapes: dict[str, Polygon],
    wall_occ: Polygon | MultiPolygon | None,
    outline_poly: Polygon | MultiPolygon | None,
) -> dict[str, dict]:
    """Allocate wall occupancy to adjacent net rooms via boundary Voronoi subdivision.

    Raises ``EvaluationError`` instead of silently falling back to net room geometry
    when wall occupancy allocation is unavailable or fails.
    """
    from D1_gt_fidelity.wall_allocation import allocate_face

    valid = {
        rid: poly
        for rid, poly in room_shapes.items()
        if poly is not None and not poly.is_empty and poly.is_valid
    }
    if not valid:
        return {}
    rooms_union = unary_union(list(valid.values()))
    alloc_region = None
    if wall_occ is not None and not wall_occ.is_empty and wall_occ.is_valid:
        alloc_region = wall_occ.difference(rooms_union)
    elif outline_poly is not None and not outline_poly.is_empty and outline_poly.is_valid:
        alloc_region = outline_poly.difference(rooms_union)
    else:
        raise EvaluationError(
            "Cannot derive wall_centerline room geometries from net_room_interior rooms without wall_occupancy or outline",
            code="scoring_precondition_failed",
            metric="O2",
        )

    allocations: dict[str, Any] = {}
    if alloc_region is not None and not alloc_region.is_empty and alloc_region.area > 1e-8:
        poly_parts = _polygon_parts(alloc_region)
        if poly_parts:
            clean_wall = unary_union(poly_parts)
            try:
                allocations, alloc_audit = allocate_face(
                    clean_wall,
                    valid,
                    sample_step_m=0.02,
                    search_radius_m=0.45,
                    max_sites=80000,
                )
            except Exception as exc:
                raise EvaluationError(
                    f"Voronoi wall-centerline allocation failed (requires Shapely >= 2.1 with GEOS >= 3.12): {exc}",
                    code="scoring_precondition_failed",
                    metric="O2",
                ) from exc
            unalloc = float(alloc_audit.get("unallocated_area_m2", 0.0))
            detached_area = math.fsum(
                float(c.get("area_m2", 0.0))
                for c in alloc_audit.get("components", [])
                if c.get("seed_mode") != "positive_length_boundary_contact"
            )
            tol_area = max(1e-3, 1e-3 * clean_wall.area)
            if unalloc > tol_area or detached_area > 1e-8:
                raise EvaluationError(
                    f"Voronoi wall-centerline allocation failed due to unallocated ({unalloc:.4f} m^2) or "
                    f"detached floating wall area ({detached_area:.4f} m^2) not in contact with valid rooms",
                    code="scoring_precondition_failed",
                    metric="O2",
                )

    result: dict[str, dict] = {}
    for rid, net_poly in valid.items():
        extra = allocations.get(rid)
        if extra is not None and not extra.is_empty:
            merged = unary_union([net_poly, extra])
            if not merged.is_valid or merged.is_empty or net_poly.difference(merged).area > 1e-8:
                raise EvaluationError(
                    f"Derived wall-centerline polygon for room {rid!r} failed containment/validity check",
                    code="scoring_precondition_failed",
                    metric="O2",
                )
            result[rid] = mapping(merged)
        else:
            result[rid] = mapping(net_poly)
    return result


def _project_edge_mode(
    raw_mode: str,
    *,
    allow_all_typed: bool = False,
    allow_door: bool,
    allow_open: bool,
    allow_spatial: bool,
) -> str | None:
    """Project an adjacency edge mode onto the active connection fields declared by the model."""
    if allow_all_typed:
        return raw_mode
    if raw_mode == "door_and_open":
        if allow_door and allow_open:
            return "door_and_open"
        if allow_door:
            return "door"
        if allow_open:
            return "open"
        if allow_spatial:
            return "spatial"
        return None
    if raw_mode == "door_or_open":
        if allow_door and allow_open:
            return "door_or_open"
        if allow_door:
            return "door"
        if allow_open:
            return "open"
        if allow_spatial:
            return "spatial"
        return None
    if raw_mode == "adjacent_without_door":
        if allow_door:
            return "adjacent_without_door"
        return "spatial" if allow_spatial else None
    if raw_mode == "door":
        if allow_door:
            return "door"
        return "spatial" if allow_spatial else None
    if raw_mode == "open":
        if allow_open:
            return "open"
        return "spatial" if allow_spatial else None
    return "spatial" if allow_spatial else None


def _filter_native_requirements(
    req_doc: dict[str, Any],
    validated_fields: set[str] | None,
    input_condition: str | None,
) -> tuple[dict[str, Any], bool]:
    """Apply uniform board & used_task_fields filtering to native d1_requirements/2.0 documents."""
    filtered = deepcopy(req_doc)

    if validated_fields is not None:
        if not validated_fields:
            filtered["room_type_count"] = False
            filtered["rooms"] = []
            filtered["relative"] = []
            filtered["adjacent"] = []
            filtered.pop("adjacency_conditions", None)
            filtered.pop("outline", None)
            filtered.pop("entrance", None)
            return filtered, False

        def _on(*names: str) -> bool:
            return bool(validated_fields.intersection(names))

        include_counts = _on("rooms", "room_counts")
        include_areas = _on("rooms", "room_areas", "areas")
        include_absolute = _on("rooms", "absolute_position", "absolute")
        include_relative = _on("relative_positions", "relative")
        allow_all_typed = _on("relations", "adjacency_edges")
        allow_door = allow_all_typed or _on("door_connections")
        allow_open = allow_all_typed or _on("open_connections")
        allow_spatial = allow_all_typed or _on("adjacent", "spatial_adjacent")
        include_adjacency = any((allow_door, allow_open, allow_spatial))
        include_outline = _on("outline")
        include_entrance = _on("entrance")
        need_rooms = any((include_counts, include_areas, include_absolute, include_relative, include_adjacency))

        filtered["room_type_count"] = bool(filtered.get("room_type_count")) and include_counts
        if not need_rooms:
            filtered["rooms"] = []
            filtered["room_type_count"] = False
            filtered["relative"] = []
            filtered["adjacent"] = []
            filtered.pop("adjacency_conditions", None)
        else:
            new_rooms = []
            for room in filtered.get("rooms") or []:
                if not isinstance(room, dict):
                    continue
                rc = deepcopy(room)
                if not include_areas:
                    rc.pop("area", None)
                if not include_absolute:
                    rc.pop("absolute", None)
                new_rooms.append(rc)
            filtered["rooms"] = new_rooms
            if not include_relative:
                filtered["relative"] = []
            if not include_adjacency:
                filtered["adjacent"] = []
                filtered.pop("adjacency_conditions", None)
            else:
                mode_by_pair: dict[tuple[str, str], str] = {}
                for pair in filtered.get("adjacent") or []:
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        mode_by_pair[tuple(sorted((str(pair[0]), str(pair[1]))))] = "spatial"
                for cond in filtered.get("adjacency_conditions") or []:
                    if not isinstance(cond, dict):
                        continue
                    pair = cond.get("pair") or cond.get("room_ids") or cond.get("rooms")
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        mode_by_pair[tuple(sorted((str(pair[0]), str(pair[1]))))] = _edge_mode_from_record(cond)
                projected: dict[tuple[str, str], str] = {}
                has_typed = False
                for key, raw_mode in sorted(mode_by_pair.items()):
                    pm = _project_edge_mode(
                        raw_mode,
                        allow_all_typed=allow_all_typed,
                        allow_door=allow_door,
                        allow_open=allow_open,
                        allow_spatial=allow_spatial,
                    )
                    if pm is None:
                        continue
                    projected[key] = pm
                    if pm != "spatial":
                        has_typed = True
                filtered["adjacent"] = [[a, b] for a, b in sorted(projected)]
                if has_typed and projected:
                    filtered["adjacency_conditions"] = [
                        {"pair": [a, b], "mode": projected[(a, b)]} for a, b in sorted(projected)
                    ]
                else:
                    filtered.pop("adjacency_conditions", None)

        if not include_outline:
            filtered.pop("outline", None)
        if not include_entrance:
            filtered.pop("entrance", None)

    if input_condition == "board2_outline_only":
        if filtered.get("outline") is None or filtered.get("entrance") is None:
            raise EvaluationError(
                "d1_requirements/2.0 under board2_outline_only requires both outline and entrance",
                code="invalid_input",
            )
    elif input_condition == "board3_outline_and_rooms":
        if filtered.get("outline") is None:
            raise EvaluationError(
                "d1_requirements/2.0 under board3_outline_and_rooms requires outline",
                code="invalid_input",
            )

    has_any = any(
        (
            bool(filtered.get("rooms") and filtered.get("room_type_count")),
            any(isinstance(r, dict) and "area" in r for r in (filtered.get("rooms") or [])),
            any(isinstance(r, dict) and "absolute" in r for r in (filtered.get("rooms") or [])),
            bool(filtered.get("relative")),
            bool(filtered.get("adjacent")),
            filtered.get("outline") is not None,
            filtered.get("entrance") is not None,
        )
    )
    return filtered, has_any


def adapt_case_inputs(
    generated_doc: dict,
    *,
    task_doc: dict | None = None,
    gt_doc: dict | None = None,
    input_condition: str | None = None,
    used_task_fields: list[str] | set[str] | None = None,
    include_gt: bool = True,
    manifest_opening_category: str | None = None,
) -> dict[str, Any]:
    """Convert clean submission / dataset JSON documents into internal PlanGrader bundles."""
    if not isinstance(generated_doc, dict):
        raise EvaluationError("generated_doc must be a JSON object")
    if task_doc is not None and not isinstance(task_doc, dict):
        raise EvaluationError("task_doc must be a JSON object")
    if include_gt and gt_doc is not None and not isinstance(gt_doc, dict):
        raise EvaluationError("gt_doc must be a JSON object")
    if not include_gt:
        gt_doc = None

    # Validate board track & used_task_fields rules upfront regardless of task schema or task presence.
    validated_fields = _resolve_board_task_fields(input_condition, used_task_fields)

    gen_case_id = str(generated_doc["case_id"]) if generated_doc.get("case_id") else None
    task_case_id = None
    if task_doc is not None:
        raw_tid = task_doc.get("task_id") or task_doc.get("case_id")
        task_case_id = str(raw_tid) if raw_tid else None
        _check_optional_id_consistency(gen_case_id, task_case_id, "Task")

    gt_case_id = None
    gt_raw_coords: dict[str, Any] = {}
    if gt_doc is not None:
        if gt_doc.get("schema") == "gt_reference/1.0":
            gt_layout_raw = gt_doc.get("layout") if isinstance(gt_doc.get("layout"), dict) else {}
            gt_case_id = str(gt_layout_raw["case_id"]) if gt_layout_raw.get("case_id") else None
            gt_raw_coords = gt_layout_raw.get("coordinates") if isinstance(gt_layout_raw.get("coordinates"), dict) else {}
        else:
            gt_case_id = str(gt_doc["case_id"]) if gt_doc.get("case_id") else None
            gt_raw_coords = gt_doc.get("coordinates") if isinstance(gt_doc.get("coordinates"), dict) else {}
        _check_optional_id_consistency(gen_case_id, gt_case_id, "Ground-truth")
        if task_case_id is not None:
            _check_optional_id_consistency(task_case_id, gt_case_id, "Ground-truth")

    case_id = gen_case_id or task_case_id or gt_case_id or "case_001"

    gen_raw_coords = generated_doc.get("coordinates") if isinstance(generated_doc.get("coordinates"), dict) else {}
    _validate_raw_coords(gen_raw_coords, "Generated")
    task_raw_coords: dict[str, Any] = {}
    if task_doc is not None:
        if task_doc.get("schema") == "d1_requirements/2.0":
            task_raw_coords = task_doc.get("coordinates") if isinstance(task_doc.get("coordinates"), dict) else {}
        elif isinstance(task_doc.get("coordinate_system"), dict):
            task_raw_coords = task_doc["coordinate_system"]
        elif isinstance(task_doc.get("coordinates"), dict):
            task_raw_coords = task_doc["coordinates"]
        _validate_raw_coords(task_raw_coords, "Task")
        _check_optional_coord_consistency(gen_raw_coords, task_raw_coords, "Task")
    if gt_doc is not None:
        _validate_raw_coords(gt_raw_coords, "Ground-truth")
        _check_optional_coord_consistency(gen_raw_coords, gt_raw_coords, "Ground-truth")
        if task_raw_coords:
            _check_optional_coord_consistency(task_raw_coords, gt_raw_coords, "Ground-truth")

    inherited_frame_id = task_raw_coords.get("frame_id") or gt_raw_coords.get("frame_id")
    coords = _normalize_coordinates(generated_doc, case_id, frame_id=inherited_frame_id)
    opening_category = _infer_opening_category(generated_doc, manifest_opening_category=manifest_opening_category)

    # Parse generated rooms and normalize room types (require explicit 'rooms' list).
    if "rooms" not in generated_doc:
        raise EvaluationError("generated.json must include an explicit 'rooms' list (use [] for an empty layout)")
    raw_rooms = generated_doc["rooms"]
    if not isinstance(raw_rooms, list):
        raise EvaluationError("generated.json 'rooms' must be a list")

    gen_rooms: list[dict] = []
    room_shapes: dict[str, Polygon] = {}
    for idx, row in enumerate(raw_rooms):
        if not isinstance(row, dict):
            raise EvaluationError(f"Room entry at index {idx} must be an object")
        raw_rid = row.get("id")
        if raw_rid is not None:
            if not isinstance(raw_rid, str) or not raw_rid.strip() or raw_rid != raw_rid.strip():
                raise EvaluationError(f"Room entry at index {idx} has invalid id {raw_rid!r}")
            rid = raw_rid
        else:
            rid = f"R{idx + 1:02d}"
        if rid in room_shapes:
            raise EvaluationError(f"Duplicate generated room id: {rid!r}")
        rtype = normalize_room_type(row.get("type") or row.get("original_type"))
        geom_json = row.get("geometry")
        room_shapes[rid] = _safe_shape(geom_json) if geom_json is not None else Polygon()
        room_entry = {"id": rid, "type": rtype, "geometry": deepcopy(geom_json)}
        if "centerline_geometry" in row:
            room_entry["centerline_geometry"] = deepcopy(row["centerline_geometry"])
        if "bounds_geometry" in row:
            room_entry["bounds_geometry"] = deepcopy(row["bounds_geometry"])
        gen_rooms.append(room_entry)

    wall_occ_json = _extract_geojson(generated_doc.get("wall_occupancy"))
    wall_occ_poly = _safe_shape(wall_occ_json) if wall_occ_json is not None else None
    if wall_occ_poly is not None and (wall_occ_poly.is_empty or not wall_occ_poly.is_valid):
        wall_occ_poly = None
        wall_occ_json = None

    interior_walls = _filter_interior_walls(generated_doc.get("walls"), set(room_shapes))
    openings = _adapt_openings(generated_doc.get("openings"), opening_category, room_shapes, wall_occ_poly)

    # Outline geometry (submitted or derived from generated footprint).
    explicit_outline_json = _extract_geojson(generated_doc.get("outline"))
    outline_json = explicit_outline_json
    outline_source = "postprocessed_prediction"
    if outline_json is None:
        footprint_parts = [p for p in room_shapes.values() if p is not None and not p.is_empty and p.is_valid]
        if wall_occ_poly is not None:
            footprint_parts.append(wall_occ_poly)
        if footprint_parts:
            fp = unary_union(footprint_parts)
            if not fp.is_empty and fp.is_valid:
                outline_json = mapping(fp)
                outline_source = "derived_from_generated_geometry"
    outline_poly = _safe_shape(outline_json) if outline_json is not None else None

    # Entrance opening resolution for D5 and D2 O7.
    raw_entrance = generated_doc.get("entrance")
    if raw_entrance is not None and not isinstance(raw_entrance, dict):
        raise EvaluationError("generated.json 'entrance' must be an object when provided")
    entry_opening = None
    if isinstance(raw_entrance, dict) and raw_entrance.get("opening_id") is not None:
        req_oid = raw_entrance["opening_id"]
        if not isinstance(req_oid, str) or not req_oid.strip():
            raise EvaluationError("entrance.opening_id must be a non-empty string")
        entry_opening = next(
            (o for o in openings if o["id"] == req_oid and o["role"] == "entry" and o["kind"] != "window"),
            None,
        )
        if entry_opening is None:
            raise EvaluationError(
                f"entrance.opening_id {req_oid!r} does not reference an entry door/passage in openings"
            )
    else:
        entry_opening = next((o for o in openings if o["role"] == "entry" and o["kind"] != "window"), None)

    entrance_seg = None
    explicit_entrance_seg = False
    if isinstance(raw_entrance, dict):
        if "segment" in raw_entrance and raw_entrance["segment"] is not None:
            entrance_seg = _validate_2d_segment(raw_entrance["segment"], "entrance.segment")
            explicit_entrance_seg = True
        elif isinstance(raw_entrance.get("geometry"), dict) and raw_entrance["geometry"].get("type") == "LineString":
            c = raw_entrance["geometry"].get("coordinates", [])
            if len(c) < 2:
                raise EvaluationError("entrance.geometry LineString must contain at least 2 points")
            entrance_seg = _validate_2d_segment([c[0], c[-1]], "entrance.geometry")
            explicit_entrance_seg = True
    if explicit_entrance_seg and entry_opening is not None:
        if wall_occ_poly is not None:
            ent_max_perp = _MAX_WALL_DEPTH_M
        elif interior_walls and any(w["thickness"] > 0 for w in interior_walls):
            ent_max_perp = max(0.02, min(_MAX_WALL_DEPTH_M, max(w["thickness"] for w in interior_walls)))
        elif explicit_outline_json is not None and coords["area_basis"] == "net_room_interior":
            ent_max_perp = 0.35
        else:
            ent_max_perp = 0.02
        _validate_entrance_alignment(
            entrance_seg,
            entry_opening["segment"],
            max_perp=ent_max_perp,
        )
    if entrance_seg is None and entry_opening is not None:
        entrance_seg = deepcopy(entry_opening["segment"])

    # Determine requirement document and room geometry frame.
    outline_basis = "outer_wall_footprint"
    entrance_basis = "entry_opening_line"
    has_task = task_doc is not None
    task_reason_if_inactive = None

    if task_doc is None:
        req_doc: dict[str, Any] = {
            "schema": "d1_requirements/2.0",
            "case_id": case_id,
            "coordinates": deepcopy(coords),
            "room_type_count": False,
            "rooms": [],
            "relative": [],
            "adjacent": [],
        }
        has_active_task_metrics = False
    elif task_doc.get("schema") == "d1_requirements/2.0":
        req_doc, has_active_task_metrics = _filter_native_requirements(task_doc, validated_fields, input_condition)
        if not has_active_task_metrics:
            task_reason_if_inactive = (
                "no_task_fields_used"
                if (validated_fields is not None and len(validated_fields) == 0)
                else "no_applicable_task_metrics"
            )
        if req_doc.get("outline"):
            outline_basis = req_doc["outline"]["basis"]
        if req_doc.get("entrance"):
            entrance_basis = req_doc["entrance"]["basis"]
        req_coords = req_doc.get("coordinates") or {}
        if req_coords.get("frame_id") and not gen_raw_coords.get("frame_id"):
            coords["frame_id"] = req_coords["frame_id"]
        if req_coords.get("scale_basis") and not gen_raw_coords.get("scale_basis"):
            coords["scale_basis"] = req_coords["scale_basis"]
    else:
        req_doc, has_active_task_metrics = _adapt_clean_task(
            task_doc,
            case_id=case_id,
            gen_coords=coords,
            outline_poly=outline_poly,
            room_shapes=room_shapes,
            outline_basis=outline_basis,
            entrance_basis=entrance_basis,
            input_condition=input_condition,
            used_task_fields=used_task_fields,
        )
        if not has_active_task_metrics:
            task_reason_if_inactive = (
                "no_task_fields_used"
                if (used_task_fields is not None and len(used_task_fields) == 0)
                else "no_applicable_task_metrics"
            )

    # Populate centerline_geometry when requirements use wall_centerline frame and O2/O3/O4 are active.
    req_frame = req_doc.get("room_geometry_frame", "net_room")
    needs_centerline = req_frame == "wall_centerline" and (
        any("area" in r or "absolute" in r for r in req_doc.get("rooms", [])) or bool(req_doc.get("relative"))
    )
    centerline_frame = None
    if needs_centerline:
        if coords["area_basis"] == "wall_centerline":
            for r in gen_rooms:
                if r["geometry"] is not None:
                    r["centerline_geometry"] = deepcopy(r["geometry"])
            centerline_frame = {
                "schema": "centerline_frame/1.0",
                "source": "postprocessed_prediction",
                "basis": "submitted_wall_centerline_rooms",
                "area_basis": "wall_centerline",
            }
        else:
            submitted_outline_poly = outline_poly if outline_source == "postprocessed_prediction" else None
            cl_map = _derive_centerline_geometries(room_shapes, wall_occ_poly, submitted_outline_poly)
            for r in gen_rooms:
                if r["geometry"] is not None:
                    r["centerline_geometry"] = cl_map.get(r["id"], deepcopy(r["geometry"]))
            centerline_frame = {
                "schema": "centerline_frame/1.0",
                "source": "derived_from_generated_geometry",
                "basis": "voronoi_wall_centerline_allocation_from_net_rooms",
                "area_basis": "wall_centerline",
            }

    # Build d1_generated/2.0.
    door_count = sum(1 for o in openings if o["kind"] == "door")
    front_door_count = sum(1 for o in openings if o["kind"] == "door" and o.get("role") == "entry")
    interior_door_count = door_count - front_door_count
    window_count = sum(1 for o in openings if o["kind"] == "window")
    open_passage_count = sum(1 for o in openings if o["kind"] == "open_passage")

    gen_internal: dict[str, Any] = {
        "schema": "d1_generated/2.0",
        "case_id": case_id,
        "coordinates": deepcopy(coords),
        "opening_category": opening_category,
        "opening_evidence": {
            "schema": "opening_evidence/1.1",
            "basis": "submitted_generated_json",
            "origin": "submitted_generated_json",
            "source_sha256": digest({"rooms": gen_rooms, "openings": openings}),
            "classification_basis": "generation_capability",
            "capability_profile": opening_category,
            "supports_doors": opening_category in {"doors", "doors_windows"},
            "supports_windows": opening_category == "doors_windows",
            "source_status": "completed",
            "interior_openings": "none" if opening_category == "none" else "complete",
            "door_count": door_count,
            "front_door_count": front_door_count,
            "interior_door_count": interior_door_count,
            "window_count": window_count,
            "open_passage_count": open_passage_count,
            "has_doors": bool(door_count),
            "has_windows": bool(window_count),
        },
        "adjacency_context": {
            "bounds_mode": "room_geometry",
            "walls_status": "provided" if interior_walls else "none",
        },
        "rooms": gen_rooms,
        "walls": interior_walls,
        "openings": openings,
    }
    if wall_occ_json is not None:
        gen_internal["wall_occupancy"] = {"geometry": wall_occ_json, "basis": "submitted_wall_occupancy"}
    if centerline_frame is not None:
        gen_internal["centerline_frame"] = centerline_frame
    if outline_json is not None:
        gen_internal["outline"] = {
            "status": "present",
            "basis": outline_basis,
            "source": outline_source,
            "geometry": outline_json,
        }
    elif req_doc.get("outline") is not None:
        gen_internal["outline"] = {
            "status": "missing",
            "basis": outline_basis,
            "source": "derived_from_generated_geometry",
        }
    if entrance_seg is not None:
        gen_internal["entrance"] = {
            "status": "present",
            "kind": "line",
            "basis": entrance_basis,
            "source": "postprocessed_prediction",
            "geometry": {"type": "LineString", "coordinates": entrance_seg},
        }
    elif req_doc.get("entrance") is not None:
        gen_internal["entrance"] = {
            "status": "missing",
            "kind": "line",
            "basis": entrance_basis,
            "source": "postprocessed_prediction",
        }

    # Seal a valid task-free matching artifact when no task rooms are active so D3-D6 run directly.
    matching_stub = None
    if not req_doc.get("rooms"):
        valid_ids = sorted(rid for rid, poly in room_shapes.items() if not poly.is_empty)
        obj_ver = "d1_o2_o5_sum_integer_v4_centerline" if req_doc.get("room_geometry_frame") == "wall_centerline" else "d1_o2_o5_sum_integer_v3"
        matching_stub = seal(
            {
                "schema": "room_matching/1.0",
                "case_id": case_id,
                "frozen": True,
                "method": "ortools_cp_sat",
                "objective_version": obj_ver,
                "geometry_version": GEOMETRY_VERSION,
                "input_digests": input_digests(req_doc, gen_internal, None),
                "pairs": {},
                "unmatched_generated": valid_ids,
                "solver": {"primary_status": "OPTIMAL", "note": "task_free_or_no_room_constraints"},
            }
        )

    spatial_context = {
        "schema": "spatial_context/1.0",
        "coordinates": deepcopy(coords),
        "representation": "independent_room_interiors",
        "single_floor_id": "F1",
        "basis": "single_storey_2d_floorplan",
        "rooms": {},
    }

    wall_entries = (
        [{"id": "W_OCC", "geometry": wall_occ_json, "basis": "submitted_wall_occupancy"}]
        if wall_occ_json is not None
        else []
    )

    d3_context: dict[str, Any] = {
        "schema": "d2_context/1.0",
        "case_id": case_id,
        "coordinates": deepcopy(coords),
        "axis": {"phi_rad": 0.0, "origin": [0.0, 0.0], "basis": "input_cartesian_axes"},
        "scale_quality": "convention",
        "boundary_default": "internal_autonomous",
        "boundary_default_basis": "submitted_room_boundaries",
        "spatial_context": deepcopy(spatial_context),
    }
    if req_doc.get("outline") is not None:
        d3_context["outline"] = deepcopy(req_doc["outline"])
    elif outline_json is not None:
        d3_context["outline"] = {"geometry": outline_json, "basis": outline_basis}

    d4_visual_context = {
        "boundary_information": "complete",
        "boundary_basis": "submitted_room_boundaries",
        "partition_wall_model": "room_boundaries_with_apertures/1.0",
        "walls": deepcopy(wall_entries),
        "openings": deepcopy(openings),
        "entry": (
            {"status": "provided", "opening_id": entry_opening["id"], "basis": "submitted_entrance"}
            if entry_opening is not None
            else {"status": "missing", "basis": "no_entry_opening_provided"}
        ),
        "geometry_completeness": "complete",
        "basis": "submitted_generated_json",
    }
    d4_context: dict[str, Any] = {
        "schema": "d3_context/1.0",
        "case_id": case_id,
        "coordinates": deepcopy(coords),
        "semantics_complete": True,
        "scale_quality": "convention",
        "axis": {"phi_rad": 0.0, "origin": [0.0, 0.0], "basis": "input_cartesian_axes"},
        "spatial_context": deepcopy(spatial_context),
        "visual_context": d4_visual_context,
    }

    d5_context: dict[str, Any] = {
        "schema": "d5_context/1.0",
        "case_id": case_id,
        "coordinates": deepcopy(coords),
        "semantics_complete": True,
        "scale_quality": "convention",
        "separator_mode": "room_boundaries",
        "obstacles_status": "none",
        "opening_scope": "none" if opening_category == "none" else "interior_and_entry",
        "geometry_completeness": "complete",
        "basis": "submitted_generated_json",
        "separators": [],
        "walls": deepcopy(wall_entries),
        "fixed_obstacles": [],
        "openings": deepcopy(openings),
        "entry": (
            {"status": "provided", "opening_id": entry_opening["id"], "basis": "submitted_entrance"}
            if entry_opening is not None
            else {"status": "missing", "basis": "no_entry_opening_provided"}
        ),
        "spatial_context": deepcopy(spatial_context),
    }

    d6_context: dict[str, Any] = {
        "schema": "d6_context/1.0",
        "case_id": case_id,
        "coordinates": deepcopy(coords),
        "semantics_complete": True,
        "scale_quality": "convention",
        "geometry_completeness": "complete",
        "obstacles_status": "none",
        "boundary_mode": "independent_exposed_unit",
        "basis": "submitted_generated_json",
        "walls": deepcopy(wall_entries),
        "fixed_obstacles": [],
        "boundary_overrides": [],
        "openings": deepcopy(openings),
        "spatial_context": deepcopy(spatial_context),
    }

    # Build D1 similarity layout and optional GT reference (no silent coordinate overwrite).
    similarity_layout = _build_similarity_layout(
        generated_doc,
        case_id=case_id,
        coords=coords,
        gen_rooms=gen_rooms,
        interior_walls=interior_walls,
        wall_occ_json=wall_occ_json,
        outline_json=outline_json,
        is_reference=False,
    )
    gt_reference = (
        _adapt_gt(gt_doc, case_id=case_id, target_coords=coords)
        if gt_doc is not None
        else None
    )

    return {
        "case_id": case_id,
        "has_task": has_task and has_active_task_metrics,
        "task_inactive_reason": task_reason_if_inactive,
        "has_gt": gt_reference is not None,
        "opening_category": opening_category,
        "requirements": req_doc,
        "generated": gen_internal,
        "matching_stub": matching_stub,
        "spatial_context": spatial_context,
        "D3_context": d3_context,
        "D4_context": d4_context,
        "D5_context": d5_context,
        "D6_context": d6_context,
        "similarity": similarity_layout,
        "reference": gt_reference,
    }


def _edge_mode_from_record(record: dict) -> str:
    """Resolve D2-O5 connection mode from a relations.adjacency_edges record."""
    if isinstance(record.get("mode"), str):
        mode = record["mode"]
        if mode not in _VALID_ADJACENCY_MODES:
            raise EvaluationError(f"Unsupported adjacency edge mode {mode!r}", metric="O5")
        return mode
    has_door = bool(record.get("door_connection"))
    has_open = bool(record.get("open_connection"))
    if has_door and has_open:
        return "door_and_open"
    if has_door:
        return "door"
    if has_open:
        return "open"
    return "spatial"


def _adapt_clean_task(
    task_doc: dict,
    *,
    case_id: str,
    gen_coords: dict,
    outline_poly,
    room_shapes: dict[str, Polygon],
    outline_basis: str,
    entrance_basis: str,
    input_condition: str | None = None,
    used_task_fields: list[str] | set[str] | None = None,
) -> tuple[dict[str, Any], bool]:
    active_fields = _resolve_board_task_fields(input_condition, used_task_fields)

    def _field_on(*names: str) -> bool:
        if active_fields is None:
            return True
        return bool(active_fields.intersection(names))

    coord_sys = task_doc.get("coordinate_system") if isinstance(task_doc.get("coordinate_system"), dict) else {}
    grid = coord_sys.get("absolute_grid") if isinstance(coord_sys.get("absolute_grid"), dict) else {}
    grid_rows = int(grid.get("rows", 15) or 15)
    grid_cols = int(grid.get("columns", 15) or 15)

    req_area_basis = (
        task_doc.get("area_basis")
        or coord_sys.get("area_basis")
        or ("wall_centerline" if "coordinate_system" in task_doc else gen_coords["area_basis"])
    )
    room_geometry_frame = "wall_centerline" if req_area_basis == "wall_centerline" else "net_room"

    req_coords = deepcopy(gen_coords)
    req_coords["area_basis"] = req_area_basis

    include_counts = _field_on("rooms", "room_counts")
    include_areas = _field_on("rooms", "room_areas", "areas")
    include_absolute = _field_on("rooms", "absolute_position", "absolute")
    include_relative = _field_on("relative_positions", "relative")
    allow_all_typed = _field_on("relations", "adjacency_edges")
    allow_door = allow_all_typed or _field_on("door_connections")
    allow_open = allow_all_typed or _field_on("open_connections")
    allow_spatial = allow_all_typed or _field_on("adjacent", "spatial_adjacent")
    include_adjacency = any((allow_door, allow_open, allow_spatial))
    need_rooms_table = any((include_counts, include_areas, include_absolute, include_relative, include_adjacency))

    # Convert rooms (O1, O2, O3).
    raw_rooms = task_doc.get("rooms") or []
    req_rooms: list[dict] = []
    if raw_rooms and need_rooms_table:
        for idx, row in enumerate(raw_rooms):
            if not isinstance(row, dict):
                continue
            rid = str(row.get("id") or f"R{idx + 1:02d}")
            rtype = normalize_room_type(row.get("type") or row.get("original_type"))
            entry: dict[str, Any] = {"id": rid, "type": rtype}
            if include_areas:
                if isinstance(row.get("area"), dict):
                    entry["area"] = deepcopy(row["area"])
                elif isinstance(row.get("area_m2"), (int, float)) and not isinstance(row.get("area_m2"), bool) and row["area_m2"] > 0:
                    entry["area"] = {"target": float(row["area_m2"])}
            if include_absolute:
                if isinstance(row.get("absolute"), str) and row["absolute"] in ABSOLUTE:
                    entry["absolute"] = row["absolute"]
                elif isinstance(row.get("absolute_position"), dict):
                    pos = row["absolute_position"]
                    r_idx = pos.get("row")
                    c_idx = pos.get("column", pos.get("col"))
                    if isinstance(r_idx, (int, float)) and isinstance(c_idx, (int, float)):
                        sec_r = min(2, max(0, int((r_idx * 3) // grid_rows)))
                        sec_c = min(2, max(0, int((c_idx * 3) // grid_cols)))
                        entry["absolute"] = ABSOLUTE[sec_r * 3 + sec_c]
            req_rooms.append(entry)
    elif isinstance(task_doc.get("room_counts"), dict) and include_counts:
        counter = 0
        for raw_type, count in sorted(task_doc["room_counts"].items()):
            if not isinstance(count, int) or count <= 0:
                continue
            rtype = normalize_room_type(raw_type)
            for _ in range(count):
                counter += 1
                req_rooms.append({"id": f"R{counter:02d}", "type": rtype})

    room_id_set = {r["id"] for r in req_rooms}

    # Convert relative positions (O4).
    req_relative: list[dict] = []
    if include_relative:
        raw_rels = task_doc.get("relative") or task_doc.get("relative_positions") or []
        seen_pairs: dict[tuple[str, str], str] = {}
        inverse = {
            "left": "right",
            "right": "left",
            "above": "below",
            "below": "above",
            "left-above": "right-below",
            "right-below": "left-above",
            "left-below": "right-above",
            "right-above": "left-below",
            "overlapping-center": "overlapping-center",
        }
        for item in raw_rels:
            if not isinstance(item, dict):
                continue
            subj, obj, rel = item.get("subject"), item.get("object"), item.get("relation")
            if subj not in room_id_set or obj not in room_id_set or subj == obj or rel not in RELATIVE:
                continue
            if (subj, obj) in seen_pairs:
                continue
            if (obj, subj) in seen_pairs and seen_pairs[(obj, subj)] != inverse[rel]:
                continue
            seen_pairs[(subj, obj)] = rel
            req_relative.append({"subject": subj, "object": obj, "relation": rel})

    # Convert spatial and typed adjacency edges (O5).
    req_adjacent: list[list[str]] = []
    derived_conditions: list[dict[str, Any]] | None = None
    if include_adjacency:
        raw_edge_modes: dict[tuple[str, str], str] = {}
        relations = task_doc.get("relations") if isinstance(task_doc.get("relations"), dict) else {}

        # Base spatial pairs from top-level 'adjacent' or relations.spatial_adjacent.
        raw_spatial = task_doc.get("adjacent")
        if raw_spatial is None:
            raw_spatial = relations.get("spatial_adjacent")
        for pair in raw_spatial or []:
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                a, b = str(pair[0]), str(pair[1])
                if a in room_id_set and b in room_id_set and a != b:
                    raw_edge_modes.setdefault(tuple(sorted((a, b))), "spatial")

        # Typed edges from relations.adjacency_edges (preserving door_connection / open_connection / mode).
        raw_typed = relations.get("adjacency_edges")
        if isinstance(raw_typed, list):
            for rec in raw_typed:
                if not isinstance(rec, dict):
                    continue
                pair = rec.get("room_ids")
                if not (isinstance(pair, (list, tuple)) and len(pair) == 2):
                    continue
                a, b = str(pair[0]), str(pair[1])
                if a not in room_id_set or b not in room_id_set or a == b:
                    continue
                key = tuple(sorted((a, b)))
                raw_edge_modes[key] = _edge_mode_from_record(rec)

        # Explicit top-level adjacency_conditions (if supplied directly in custom task JSON).
        raw_explicit_conds = task_doc.get("adjacency_conditions")
        if isinstance(raw_explicit_conds, list):
            for rec in raw_explicit_conds:
                if not isinstance(rec, dict):
                    continue
                pair = rec.get("pair") or rec.get("room_ids") or rec.get("rooms")
                if not (isinstance(pair, (list, tuple)) and len(pair) == 2):
                    continue
                a, b = str(pair[0]), str(pair[1])
                if a not in room_id_set or b not in room_id_set or a == b:
                    continue
                key = tuple(sorted((a, b)))
                raw_edge_modes[key] = _edge_mode_from_record(rec)

        edge_modes: dict[tuple[str, str], str] = {}
        has_non_spatial = False
        for key, raw_mode in sorted(raw_edge_modes.items()):
            pm = _project_edge_mode(
                raw_mode,
                allow_all_typed=allow_all_typed,
                allow_door=allow_door,
                allow_open=allow_open,
                allow_spatial=allow_spatial,
            )
            if pm is None:
                continue
            edge_modes[key] = pm
            if pm != "spatial":
                has_non_spatial = True

        req_adjacent = [[a, b] for a, b in sorted(edge_modes)]
        if has_non_spatial and edge_modes:
            derived_conditions = [{"pair": [a, b], "mode": edge_modes[(a, b)]} for a, b in sorted(edge_modes)]

    # Convert outline (O6).
    req_outline = None
    if _field_on("outline") and task_doc.get("outline") is not None:
        task_outline_geom = _extract_geojson(task_doc["outline"])
        if task_outline_geom is not None:
            req_outline = {"basis": outline_basis, "geometry": task_outline_geom}

    # Convert entrance (O7).
    req_entrance = None
    if _field_on("entrance") and isinstance(task_doc.get("entrance"), dict):
        ent = task_doc["entrance"]
        ent_geom = None
        if isinstance(ent.get("segment"), (list, tuple)) and len(ent["segment"]) == 2:
            ent_geom = {
                "type": "LineString",
                "coordinates": _validate_2d_segment(ent["segment"], "task.entrance.segment"),
            }
        elif isinstance(ent.get("geometry"), dict):
            ent_geom = deepcopy(ent["geometry"])
        if ent_geom is not None:
            kind = "area" if ent_geom.get("type") in {"Polygon", "MultiPolygon"} else "line"
            req_entrance = {
                "kind": kind,
                "basis": entrance_basis,
                "position_tolerance_m": float(ent.get("position_tolerance_m", 0.05)),
                "geometry": ent_geom,
            }

    if input_condition == "board2_outline_only" and (req_outline is None or req_entrance is None):
        raise EvaluationError(
            "Task brief under input_condition='board2_outline_only' must provide both 'outline' and 'entrance'",
            code="invalid_input",
        )
    if input_condition == "board3_outline_and_rooms" and req_outline is None:
        raise EvaluationError(
            "Task brief under input_condition='board3_outline_and_rooms' must provide 'outline'",
            code="invalid_input",
        )

    # Reference bounds for O3 / O4 must come solely from task metadata (never altered by generated geometry).
    ref_bounds = None
    raw_bounds = coord_sys.get("bounds") or task_doc.get("reference_bounds")
    if isinstance(raw_bounds, (list, tuple)) and len(raw_bounds) == 4 and raw_bounds[2] > raw_bounds[0] and raw_bounds[3] > raw_bounds[1]:
        ref_bounds = [float(x) for x in raw_bounds]
    elif req_outline is not None:
        b = _safe_shape(req_outline["geometry"]).bounds
        if len(b) == 4 and b[2] > b[0] and b[3] > b[1]:
            ref_bounds = [float(x) for x in b]
    elif task_doc.get("outline") is not None:
        t_out = _extract_geojson(task_doc["outline"])
        if t_out is not None:
            b = _safe_shape(t_out).bounds
            if len(b) == 4 and b[2] > b[0] and b[3] > b[1]:
                ref_bounds = [float(x) for x in b]

    needs_ref_bounds = any("absolute" in r for r in req_rooms) or bool(req_relative)
    if ref_bounds is None and needs_ref_bounds:
        raise EvaluationError(
            "Task requires absolute/relative position metrics (O3/O4) but does not provide coordinate_system.bounds, reference_bounds, or outline",
            code="needs_data",
        )

    has_any_metric = any(
        (
            bool(req_rooms and include_counts),
            any("area" in r for r in req_rooms),
            any("absolute" in r for r in req_rooms),
            bool(req_relative),
            bool(req_adjacent),
            req_outline is not None,
            req_entrance is not None,
        )
    )

    req_doc: dict[str, Any] = {
        "schema": "d1_requirements/2.0",
        "case_id": case_id,
        "coordinates": req_coords,
        "room_geometry_frame": room_geometry_frame,
        "room_type_count": bool(req_rooms and include_counts),
        "rooms": req_rooms,
        "relative": req_relative,
        "adjacent": req_adjacent,
        "rules": {
            "profile": PROFILE,
            "multipart_center": "largest_component_polylabel",
            **({"reference_bounds": ref_bounds} if ref_bounds is not None else {}),
        },
    }
    if req_outline is not None:
        req_doc["outline"] = req_outline
    if req_entrance is not None:
        req_doc["entrance"] = req_entrance
    if derived_conditions is not None and req_adjacent:
        req_doc["adjacency_conditions"] = derived_conditions
    return req_doc, has_any_metric


def _build_similarity_layout(
    raw_doc: dict,
    *,
    case_id: str,
    coords: dict,
    gen_rooms: list[dict],
    interior_walls: list[dict],
    wall_occ_json: dict | None,
    outline_json: dict | None,
    is_reference: bool,
) -> dict[str, Any]:
    sim_rooms = []
    for r in gen_rooms:
        sim_rooms.append(
            {
                "id": r["id"],
                "type": to_similarity_type(r["type"], allow_unknown=not is_reference),
                "geometry": deepcopy(r["geometry"]),
            }
        )
    layout: dict[str, Any] = {
        "schema": "similarity_layout/1.0",
        "case_id": case_id,
        "coordinates": deepcopy(coords),
        "semantic_contract": "common_room_functions/1.0",
        "provenance": {"semantic_profile": "common_room_functions/1.0"},
        "adjacency_context": {
            "bounds_mode": "room_geometry",
            "walls_status": "provided" if interior_walls else "none",
        },
        "rooms": sim_rooms,
        "walls": deepcopy(interior_walls),
    }
    if wall_occ_json is not None:
        layout["wall_occupancy"] = {"geometry": deepcopy(wall_occ_json), "basis": "submitted_wall_occupancy"}
    if outline_json is not None:
        layout["envelope"] = {
            "geometry": deepcopy(outline_json),
            "basis": "outer_wall_footprint",
            "source": "reference_layout" if is_reference else "generated_layout",
        }
    return layout


def _adapt_gt(gt_doc: dict, *, case_id: str, target_coords: dict) -> dict[str, Any]:
    """Adapt a user-supplied ground-truth layout JSON into ``gt_reference/1.0``."""
    if not isinstance(gt_doc, dict):
        raise EvaluationError("gt_doc must be a JSON object")
    if gt_doc.get("schema") == "gt_reference/1.0":
        return deepcopy(gt_doc)

    gt_case_id = str(gt_doc["case_id"]) if gt_doc.get("case_id") else case_id
    gt_coords = deepcopy(target_coords)
    raw_gt_coords = gt_doc.get("coordinates")
    if raw_gt_coords is not None and not isinstance(raw_gt_coords, dict):
        raise EvaluationError("Ground-truth 'coordinates' must be an object")
    raw_gt_coords = raw_gt_coords or {}
    for key in ("frame_id", "unit", "x", "y", "scale_basis", "area_basis"):
        if raw_gt_coords.get(key) is not None:
            gt_coords[key] = raw_gt_coords[key]

    raw_rooms = gt_doc.get("rooms", [])
    if not isinstance(raw_rooms, list) or not raw_rooms:
        raise EvaluationError("Ground-truth JSON must contain a non-empty 'rooms' list")
    gt_rooms = []
    gt_shapes: dict[str, Polygon] = {}
    for idx, row in enumerate(raw_rooms):
        if not isinstance(row, dict):
            raise EvaluationError(f"Ground-truth room at index {idx} must be an object")
        rid = str(row.get("id") or f"R{idx + 1:02d}")
        if rid in gt_shapes:
            raise EvaluationError(f"Duplicate ground-truth room id: {rid!r}")
        rtype = normalize_room_type(row.get("type") or row.get("original_type"))
        gt_rooms.append({"id": rid, "type": rtype, "geometry": deepcopy(row.get("geometry"))})
        gt_shapes[rid] = _safe_shape(row.get("geometry"))

    wall_occ_json = _extract_geojson(gt_doc.get("wall_occupancy"))
    outline_json = _extract_geojson(gt_doc.get("outline"))
    interior_walls = _filter_interior_walls(gt_doc.get("walls"), set(gt_shapes))

    if outline_json is not None:
        env_poly = _safe_shape(outline_json)
        if not env_poly.is_valid or any(
            not env_poly.buffer(1e-6).covers(p) for p in gt_shapes.values() if not p.is_empty
        ):
            outline_json = None

    gt_layout = _build_similarity_layout(
        gt_doc,
        case_id=gt_case_id,
        coords=gt_coords,
        gen_rooms=gt_rooms,
        interior_walls=interior_walls,
        wall_occ_json=wall_occ_json,
        outline_json=outline_json,
        is_reference=True,
    )

    geoms = [p for p in gt_shapes.values() if p is not None and not p.is_empty]
    if wall_occ_json is not None:
        geoms.append(_safe_shape(wall_occ_json))
    if outline_json is not None:
        geoms.append(_safe_shape(outline_json))
    minx, miny, maxx, maxy = unary_union(geoms).bounds
    pad = max(2.5, 0.25 * max(maxx - minx, maxy - miny))
    bounds = [float(minx - pad), float(miny - pad), float(maxx + pad), float(maxy + pad)]

    ref: dict[str, Any] = {
        "schema": "gt_reference/1.0",
        "reference_id": str(gt_doc.get("reference_id") or f"{gt_case_id}:gt"),
        "source_provenance": {
            "source": "user_provided_gt",
            "semantic_profile": "common_room_functions/1.0",
        },
        "canvas": {"bounds": bounds, "basis": "gt_footprint_padded_margin"},
        "layout": gt_layout,
    }
    ref["reference_sha256"] = digest(ref)
    return ref
