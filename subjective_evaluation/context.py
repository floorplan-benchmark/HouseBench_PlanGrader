"""Build anonymous physical vector briefs and rendered plan PNGs for subjective review (no objective scores)."""
from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path

from shapely import affinity
from shapely.geometry import mapping, shape

from .anonymization import identity_values

VERSION = "open_review_context/1.1-vectors"
_SCALE_LEVELS = {"verified", "dimension_calibrated", "estimated", "convention", "unknown"}
_FUNCTIONS = {
    "living": "living",
    "livingroom": "living",
    "lounge": "living",
    "familyroom": "living",
    "dining": "dining",
    "diningroom": "dining",
    "alcove": "dining",
    "kitchen": "kitchen",
    "cooking": "kitchen",
    "kitchenopen": "kitchen",
    "kitchenette": "kitchen",
    "bedroom": "bedroom",
    "masterroom": "master bedroom",
    "masterbedroom": "master bedroom",
    "secondroom": "secondary bedroom",
    "secondarybedroom": "secondary bedroom",
    "childroom": "child bedroom",
    "childbedroom": "child bedroom",
    "guestroom": "guest bedroom",
    "guestbedroom": "guest bedroom",
    "commonroom": "bedroom",
    "bathroom": "bathroom",
    "bath": "bathroom",
    "bathshower": "bathroom",
    "toilet": "bathroom",
    "wc": "bathroom",
    "washroom": "bathroom",
    "study": "study",
    "studyroom": "study",
    "office": "study",
    "corridor": "corridor",
    "hallway": "corridor",
    "hall": "corridor",
    "foyer": "entrance hall",
    "entrance": "entrance hall",
    "entry": "entrance hall",
    "entrylobby": "entrance hall",
    "balcony": "balcony",
    "terrace": "terrace",
    "laundry": "laundry",
    "laundryroom": "laundry",
    "storage": "storage",
    "closet": "storage",
    "closetwalkin": "storage",
    "walkin": "storage",
    "wallin": "storage",
    "utility": "utility",
    "equipment": "utility",
    "technical": "utility",
    "technicalroom": "utility",
    "staircase": "stairs",
    "stairs": "stairs",
    "stair": "stairs",
    "ldk": "living / dining / kitchen",
    "livingdiningkitchen": "living / dining / kitchen",
    "livingdining": "living / dining",
    "livingkitchen": "living / kitchen",
}


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _enum(value, allowed: set[str], default: str = "unknown") -> str:
    return value if isinstance(value, str) and value in allowed else default


def _functions(unit: dict) -> list[str]:
    values: list[str] = []
    for name in unit.get("functions", []):
        key = "".join(c for c in str(name).casefold() if c not in " _-")
        mapped = _FUNCTIONS.get(key, "unspecified function")
        if mapped not in values:
            values.append(mapped)
    return values or ["unspecified function"]


def _geometry(value, factor: float = 1.0):
    if not value:
        return None
    if isinstance(value, dict) and "geometry" in value:
        value = value["geometry"]
    if not value:
        return None
    geom = shape(value)
    if factor != 1.0:
        geom = affinity.scale(geom, xfact=factor, yfact=factor, origin=(0, 0))
    return mapping(geom)


def _line(row: dict, factor: float):
    if row.get("segment") is not None:
        return _geometry({"type": "LineString", "coordinates": row["segment"]}, factor)
    if row.get("geometry"):
        return _geometry(row["geometry"], factor)
    if row.get("start") is not None and row.get("end") is not None:
        return _geometry({"type": "LineString", "coordinates": [row["start"], row["end"]]}, factor)
    return None


def _refs(row: dict, source_map: dict[str, str], unit_map: dict[str, str]) -> tuple[list[str], bool]:
    refs = row.get("room_ids", row.get("source_room_ids", []))
    namespace = row.get("room_id_namespace", "source")
    lookup = unit_map if namespace == "unit" else source_map
    return sorted({lookup[x] for x in refs if x in lookup}), bool(any(x not in lookup for x in refs))


def _reference_scenario(config: dict | None) -> dict | None:
    """Expose only frozen D6 reference construction assumptions; never leak thresholds or scores."""
    if not isinstance(config, dict):
        return None
    numeric = {
        "construction": [
            "room_height_m", "window_sill_m", "window_head_m", "door_height_m",
            "glass_visible_transmittance", "ceiling_reflectance", "wall_reflectance",
            "floor_reflectance", "ground_reflectance",
        ],
        "environment": ["north_angle_deg"],
        "daylight": ["sensor_height_m", "sky_horizontal_illuminance_lux"],
    }
    enums = {
        "construction": {
            "balcony_mode": {"enclosed_reference"},
            "door_glazing_policy": {"balcony_glass_other_opaque/1.0"},
            "window_geometry_policy": {"source_vertical_else_shared_reference"},
            "reference_window_profile": {"ideal_fully_openable_rectangle/1.0"},
        },
        "environment": {"boundary_mode": {"independent_exposed_unit", "provided"}},
        "daylight": {"method": {"cie_standard_overcast_df"}},
        "ventilation": {
            "indoor_doors": {"open"},
            "entry_door": {"closed"},
            "unknown_window_policy": {"shared_reference_fully_openable"},
        },
    }
    result: dict[str, dict] = {}
    for group in ["construction", "environment", "daylight", "ventilation"]:
        source = config.get(group, {})
        if not isinstance(source, dict):
            raise ValueError(f"Reference scenario group must be a JSON object: {group}")
        values = {}
        for key in numeric.get(group, []):
            if key in source:
                if not _number(source[key]):
                    raise ValueError(f"Reference scenario value must be finite: {key}")
                values[key] = float(source[key])
        for key, allowed in enums.get(group, {}).items():
            if key in source:
                if source[key] not in allowed:
                    raise ValueError(f"Unknown reference scenario enum for: {key}")
                values[key] = source[key]
        if values:
            result[group] = values
    if not result:
        return None
    notes = [
        "These parameters define the controlled reference scenario used by the frozen evaluation; they do not imply the generator produced these construction details or represent field measurements."
    ]
    construction = result.get("construction", {})
    if construction.get("door_glazing_policy"):
        notes.append(
            "Reference door glazing: doors connected to balconies are treated as glazed while other standard doors are treated as opaque unless explicitly declared otherwise."
        )
    if construction.get("balcony_mode"):
        notes.append(
            "Balconies without explicit open/enclosed metadata follow the enclosed reference assumption; explicit balcony attributes take precedence."
        )
    if construction.get("window_geometry_policy"):
        notes.append(
            "Window sill, window head, and door height are fallback reference values when vertical dimensions are absent."
        )
    if result.get("ventilation"):
        notes.append(
            "Natural ventilation assumes interior doors open and the front entry door closed; unspecified window types use an ideal openable rectangle proxy rather than measured airflow."
        )
    if result.get("daylight", {}).get("method"):
        notes.append(
            "Daylight reference assumptions are controlled comparison parameters rather than site-specific sunlight or weather measurements."
        )
    return {
        "schema": "d6_public_reference_scenario/1.0",
        "basis": "same_frozen_evaluation_configuration",
        "values": result,
        "interpretation": notes,
    }


def _public_geometry(packet: dict, dimension: str, *, reference_config: dict | None = None) -> tuple[dict, dict[str, str]]:
    coordinates = packet.get("coordinates", {})
    factor = {"m": 1.0, "cm": 0.01, "mm": 0.001}.get(coordinates.get("unit"))
    if factor is None:
        raise ValueError("Subjective review requires metric coordinates convertible to metres (m, cm, or mm)")
    units = packet.get("units", [])
    unit_map = {u["id"]: f"U{i + 1:02d}" for i, u in enumerate(units)}
    source_map = {sid: unit_map[u["id"]] for u in units for sid in u.get("source_room_ids", [u["id"]])}
    context_key = {"D3": None, "D4": "visual_context", "D5": "circulation_context", "D6": "environment_context"}[dimension]
    context = (packet.get(context_key, {}) or {}) if context_key else {}
    data: dict = {
        "schema": VERSION,
        "dimension": dimension,
        "coordinates": {"unit": "m", "y": _enum(coordinates.get("y"), {"up", "down"}, "down")},
        "rooms": [],
        "openings": [],
        "walls": [],
        "separators": [],
        "fixed_obstacles": [],
        "components": [],
        "boundary_overrides": [],
        "open_courtyards": [],
    }
    for unit in units:
        uid = unit_map[unit["id"]]
        row: dict = {
            "id": uid,
            "functions": _functions(unit),
            "geometry": _geometry(unit.get("geometry"), factor),
            "raw_geometry": [_geometry(g, factor) for g in unit.get("raw_geometry", []) if g],
            "applicable": unit.get("applicable", True),
        }
        attrs = unit.get("attributes", {})
        for key, allowed in [("balcony_openness", {"open", "enclosed"}), ("access", {"private", "public"})]:
            if attrs.get(key) in allowed:
                row[key] = attrs[key]
        if type(attrs.get("roofed")) is bool:
            row["roofed"] = attrs["roofed"]
        if attrs.get("owner_id") in unit_map:
            row["owner_id"] = unit_map[attrs["owner_id"]]
        if unit.get("numerical_component_evidence"):
            from preprocessing.numerical_components import validate as validate_numerical

            numerical = validate_numerical(unit)
            ignored = set(numerical["ignored_source_component_indices"])
            row["numerical_geometry_note"] = {
                "status": numerical["status"],
                "original_geometry_preserved": True,
                "ignored_source_component_indices": sorted(ignored),
                "components": [
                    {
                        "source_component_index": c["source_component_index"],
                        "area_m2": float(c["area_m2"]) * factor ** 2,
                        "geometry": _geometry(c["geometry"], factor),
                    }
                    for c in numerical["components"]
                    if c["source_component_index"] in ignored
                ],
                "explanation": (
                    "Verified floating-point sliver produced by wall subtraction; original geometry is preserved and listed slivers do not represent separate rooms."
                    if numerical["status"] == "verified_physical_domain"
                    else "This unit contains only numerically degenerate slivers without a usable primary room body."
                ),
            }
        data["rooms"].append(row)

    for component in packet.get("components", []):
        if component.get("unit_id") in unit_map:
            data["components"].append(
                {
                    "id": f"C{len(data['components']) + 1:02d}",
                    "unit_id": unit_map[component["unit_id"]],
                    "geometry": _geometry(component.get("geometry"), factor),
                }
            )

    for field, prefix in [("boundary_overrides", "E"), ("open_courtyards", "Y")]:
        for row in context.get(field, []) or []:
            geo = _line(row, factor)
            if geo:
                data[field].append(
                    {
                        "id": f"{prefix}{len(data[field]) + 1:02d}",
                        "geometry": geo,
                        "kind": _enum(row.get("kind"), {"party_wall", "core", "sealed", "outdoor", "courtyard"}),
                    }
                )

    wall_map: dict[str, str] = {}
    for field, prefix in [("walls", "W"), ("separators", "L"), ("structural_wall_lines", "L"), ("fixed_obstacles", "B")]:
        target = "separators" if field == "structural_wall_lines" else field
        for row in context.get(field, []) or []:
            geo = _line(row, factor)
            if not geo:
                continue
            ref = f"{prefix}{len(data[target]) + 1:02d}"
            if row.get("id"):
                wall_map[row["id"]] = ref
            data[target].append({"id": ref, "geometry": geo})

    openings = list(context.get("openings", []) or [])
    if dimension == "D3":
        for unit in units:
            for opening in unit.get("known_openings", []):
                row = dict(opening)
                row.setdefault("room_ids", unit.get("source_room_ids", [unit["id"]]))
                openings.append(row)

    opening_map: dict[str, str] = {}
    for i, opening in enumerate(openings):
        oid = f"O{i + 1:02d}"
        if opening.get("id"):
            opening_map[opening["id"]] = oid
        refs, unknown = _refs(opening, source_map, unit_map)
        width = opening.get("effective_width")
        width_known = opening.get("width_status") != "unknown" and _number(width)
        row = {
            "id": oid,
            "kind": _enum(opening.get("kind"), {"door", "window", "open_passage"}),
            "role": _enum(opening.get("role"), {"entry", "interior", "exterior"}),
            "room_ids": refs,
            "references_complete": not unknown,
            "geometry": _line(opening, factor),
            "effective_width_m": float(width) * factor if width_known else None,
            "width_status": "known" if width_known else "unknown",
        }
        if opening.get("host_id") in wall_map:
            row["host_id"] = wall_map[opening["host_id"]]
        if opening.get("native_geometry"):
            row["source_area_geometry"] = _geometry(opening["native_geometry"], factor)
        aperture = opening.get("aperture", {})
        if aperture.get("cut_geometry"):
            row["aperture"] = {"cut_geometry": _geometry(aperture["cut_geometry"], factor), "faces": []}
            for face in aperture.get("faces", []):
                row["aperture"]["faces"].append(
                    {
                        "room_id": source_map.get(face.get("room_id"), unit_map.get(face.get("room_id"))),
                        "geometry": _line(face, factor),
                    }
                )
            if aperture.get("external_face"):
                row["aperture"]["external_face"] = _line({"segment": aperture["external_face"]}, factor)
            if _number(aperture.get("source_thickness_m")):
                row["aperture"]["wall_thickness_m"] = aperture["source_thickness_m"]
            contacts = aperture.get("verified_contacts")
            if isinstance(contacts, dict):
                components = []
                for component in contacts.get("components", []):
                    components.append(
                        {
                            "id": component["id"],
                            "clear_width_m": component["clear_width_m"],
                            "axis_geometry": _line({"segment": component["axis_segment"]}, factor),
                            "cut_geometry": _geometry(component["cut_geometry"], factor),
                            "faces": [
                                {
                                    "room_id": source_map.get(f.get("room_id"), unit_map.get(f.get("room_id"))),
                                    "geometry": _line(f, factor),
                                }
                                for f in component["faces"]
                            ],
                            "external_face": (
                                _line({"segment": component["external_face"]}, factor)
                                if component.get("external_face")
                                else None
                            ),
                        }
                    )
                row["aperture"]["verified_contacts"] = {
                    "schema": contacts["schema"],
                    "components": components,
                    "clear_width_total_m": contacts["clear_width_total_m"],
                }
        for key in ["glazed", "transparent"]:
            if type(opening.get(key)) is bool:
                row[key] = opening[key]
        if opening.get("operability") in {"fixed", "operable", "reference"}:
            row["operability"] = opening["operability"]
        for key in ["sill_m", "head_m", "opening_fraction", "effective_openable_area_m2"]:
            if _number(opening.get(key)):
                row[key] = opening[key]
        diagnostic = opening.get("geometry_validity")
        if isinstance(diagnostic, dict):
            row["geometry_validity"] = {
                key: deepcopy(diagnostic[key])
                for key in ["schema", "status", "reasons", "source_geometry_preserved", "geometry_completeness"]
                if key in diagnostic
            }
        data["openings"].append(row)

    unresolved = context.get("unresolved_opening_observations", packet.get("unresolved_opening_observations", []))
    if unresolved:
        from preprocessing.unresolved_openings import validate_observations

        validate_observations(
            unresolved,
            set(source_map) | set(unit_map),
            known_opening_ids=[o["id"] for o in openings if o.get("id")],
            entry=context.get("entry"),
            geometry_completeness=context.get("geometry_completeness"),
            opening_resolution_status=context.get("opening_resolution_status"),
        )
        data["unresolved_opening_observations"] = []
        for opening in unresolved:
            refs, unknown = _refs(opening, source_map, unit_map)
            diagnostic = opening["diagnostic"]
            public_diagnostic: dict = {
                "reason": _enum(
                    diagnostic.get("reason"),
                    {"rejected_exceeds_native_pixel_tolerance", "native_area_has_no_verified_wall_projection"},
                    "unresolved_area_observation",
                )
            }
            for key in ["candidate_width_m", "displacement_m", "native_pixel_tolerance_m"]:
                if _number(diagnostic.get(key)):
                    public_diagnostic[key] = float(diagnostic[key]) * factor
            if diagnostic.get("candidate_segment"):
                public_diagnostic["rejected_candidate_geometry"] = _line({"segment": diagnostic["candidate_segment"]}, factor)
            data["unresolved_opening_observations"].append(
                {
                    "id": f"X{len(data['unresolved_opening_observations']) + 1:02d}",
                    "kind": opening["kind"],
                    "role": opening["role"],
                    "room_ids": refs,
                    "references_complete": not unknown,
                    "geometry": _geometry(opening["geometry"], factor),
                    "status": "unresolved_native_area_projection",
                    "effective_width_m": None,
                    "width_status": "unknown",
                    "source_geometry_preserved": True,
                    "diagnostic": public_diagnostic,
                }
            )

    entry = context.get("entry", {})
    entry_ids = [o["id"] for o in data["openings"] if o["role"] == "entry"]
    status = _enum(entry.get("status"), {"provided", "missing", "unknown"}, "provided" if entry_ids else "unknown")
    selected = opening_map.get(entry.get("opening_id"))
    data["entry"] = {"status": status, "opening_ids": [selected] if selected else entry_ids}

    data["opening_information"] = _enum(
        context.get("geometry_completeness", context.get("opening_information")),
        {"complete", "partial", "none", "unknown"},
    )
    if unresolved:
        data["source_geometry_completeness"] = _enum(
            context.get("geometry_completeness"), {"complete", "partial", "unknown"}, "unknown"
        )
        data["opening_information"] = "partial"
    if dimension == "D3" and not openings:
        data["opening_information"] = "not_supplied_for_this_dimension"
    data["scale_quality"] = _enum(packet.get("scale_quality", context.get("scale_quality")), _SCALE_LEVELS)
    data["opening_category"] = _enum(
        packet.get("opening_category", context.get("opening_category")),
        {"none", "doors", "doors_windows"},
    )
    if dimension == "D6":
        data["boundary_mode"] = _enum(context.get("boundary_mode"), {"independent_exposed_unit", "provided", "declared"})
        reference = _reference_scenario(reference_config)
        if reference is not None:
            data["reference_scenario"] = reference
    return data, unit_map


def _review_geometry(value):
    """Round coordinates to 3 decimals for readability only when validity and topology stay intact."""
    if value is None:
        return None

    def round_values(v):
        if isinstance(v, float):
            return round(v, 3)
        if isinstance(v, list):
            return [round_values(x) for x in v]
        if isinstance(v, tuple):
            return [round_values(x) for x in v]
        if isinstance(v, dict):
            return {k: round_values(x) for k, x in v.items()}
        return v

    source = shape(value)
    candidate = round_values(value)
    rounded = shape(candidate)

    def structure(g):
        if g.geom_type == "Polygon":
            return ("Polygon", len(g.interiors))
        if hasattr(g, "geoms"):
            return (g.geom_type, tuple(structure(p) for p in g.geoms))
        return (g.geom_type,)

    if not source.is_valid or not rounded.is_valid or source.is_empty != rounded.is_empty or structure(source) != structure(rounded):
        return value
    if (source.area > 0 and rounded.area == 0) or (source.length > 0 and rounded.length == 0):
        return value
    return candidate


def _brief(data: dict) -> dict:
    brief: dict = {
        "dimension": data["dimension"],
        "coordinates": data["coordinates"],
        "scale": {
            "quality": data["scale_quality"],
            "source": "Metric vector geometry from unified evaluation input (not independently field-measured).",
            "note": "Judge usability at the provided scale; scale_quality indicates source provenance without restricting ordinary architectural judgment.",
        },
        "room_count": len(data["rooms"]),
        "rooms": [],
        "openings": [],
        "entry": data["entry"],
        "opening_category": data["opening_category"],
        "opening_information": data["opening_information"],
        "notes": [
            "Each room geometry is an actual net interior polygon (not a bounding box) and each opening geometry is its actual axis in metres; coordinates are rounded to 3 decimal places unless full precision is needed to preserve topology.",
            "Net areas and effective_width_m are exact unrounded/independent values; an opening axis inside a thick wall need not lie directly on a net room edge and should be interpreted using room_ids and wall_thickness_m rather than assumed floating.",
            "The rendered PNG and vector brief come from the same frozen geometry; self-intersections, overlaps, detachments, and missing openings are preserved unmodified.",
            "Each ID represents an independently declared room interior; a single valid polygon does not guarantee non-overlap with neighbors. Invalid source geometries with raw coordinates remain evaluable defects rather than missing data.",
        ],
    }

    for room in data["rooms"]:
        geom = shape(room["geometry"]) if room.get("geometry") else None
        valid = geom is not None and not geom.is_empty and geom.is_valid
        has_source = (geom is not None and not geom.is_empty) or any(not shape(g).is_empty for g in room["raw_geometry"])
        row: dict = {
            "id": room["id"],
            "functions": room["functions"],
            "net_area_m2": round(geom.area, 3) if valid else None,
            "geometry": _review_geometry(room["geometry"]),
            "geometry_status": "valid" if valid else ("invalid_source_geometry" if has_source else "empty_or_missing_geometry"),
        }
        if room["geometry"] is None:
            row["raw_geometry"] = [_review_geometry(g) for g in room["raw_geometry"]]
        for key in ["balcony_openness", "roofed", "owner_id", "access", "numerical_geometry_note"]:
            if key in room:
                row[key] = room[key]
        brief["rooms"].append(row)

    # Restore exact coordinates whenever display rounding would alter pairwise contact or overlap topology.
    while True:
        restore_ids: set[int] = set()
        for i, a in enumerate(data["rooms"]):
            if not a.get("geometry"):
                continue
            ga = shape(a["geometry"])
            if not ga.is_valid:
                continue
            for j, b in enumerate(data["rooms"][i + 1 :], i + 1):
                if not b.get("geometry"):
                    continue
                gb = shape(b["geometry"])
                if not gb.is_valid:
                    continue
                original = ga.intersection(gb)
                compact = shape(brief["rooms"][i]["geometry"]).intersection(shape(brief["rooms"][j]["geometry"]))
                if (
                    original.is_empty != compact.is_empty
                    or (original.area > 1e-12) != (compact.area > 1e-12)
                    or original.geom_type != compact.geom_type
                ):
                    restore_ids.update(k for k in (i, j) if brief["rooms"][k]["geometry"] != data["rooms"][k]["geometry"])
        if not restore_ids:
            break
        for i in restore_ids:
            brief["rooms"][i]["geometry"] = data["rooms"][i]["geometry"]

    for opening in data["openings"]:
        row = {k: opening[k] for k in ["id", "kind", "role", "room_ids", "effective_width_m", "width_status"]}
        row["geometry"] = _review_geometry(opening["geometry"])
        row["geometry_interpretation"] = (
            "stored_opening_axis" if (opening.get("geometry") or {}).get("type") == "LineString" else "stored_opening_geometry"
        )
        if opening.get("aperture", {}).get("wall_thickness_m") is not None:
            row["wall_thickness_m"] = opening["aperture"]["wall_thickness_m"]
        if row["effective_width_m"] is not None:
            row["effective_width_m"] = round(row["effective_width_m"], 6)
        for key in ["glazed", "transparent", "operability", "sill_m", "head_m", "opening_fraction", "geometry_validity"]:
            if key in opening:
                row[key] = opening[key]
        if opening.get("aperture", {}).get("verified_contacts"):
            contacts = opening["aperture"]["verified_contacts"]
            row["actual_contact_widths_m"] = [r["clear_width_m"] for r in contacts["components"]]
            row["actual_contact_segments"] = [_review_geometry(r["axis_geometry"]) for r in contacts["components"]]
            row["actual_contact_width_total_m"] = contacts["clear_width_total_m"]
            row["contact_note"] = (
                "Original axis and nominal width are preserved; verified continuous contact sub-segments are listed separately without bridging solid wall gaps."
            )
        if not opening["references_complete"]:
            row["connections_status"] = "partially_unknown"
        if opening.get("source_area_geometry"):
            row["source_area_geometry"] = deepcopy(opening["source_area_geometry"])
        brief["openings"].append(row)

    if data.get("unresolved_opening_observations"):
        brief["unresolved_opening_observations"] = deepcopy(data["unresolved_opening_observations"])
        brief["source_geometry_completeness"] = data["source_geometry_completeness"]
        brief["opening_resolution_status"] = "partial"
        for row in brief["unresolved_opening_observations"]:
            row["source_area_m2"] = float(shape(row["geometry"]).area)
        brief["notes"].append(
            "Orange X-labeled polygons are observed native door regions that could not be verified as wall apertures; candidate axes are rejection diagnostics only and prove neither passability nor confirmed absence."
        )

    if data["opening_information"] == "not_supplied_for_this_dimension":
        brief["notes"].append("Doors and windows are not supplied for this dimension; do not infer missing openings from their absence here.")
    if data["dimension"] == "D3":
        brief["notes"].append(
            "This view focuses on net room interiors and omits unprovided wall thickness and openings; thin white gaps between net interiors may represent walls rather than detached rooms or missing doors."
        )
    if data.get("boundary_mode"):
        brief["boundary_mode"] = data["boundary_mode"]
        brief["notes"].append(
            "Daylight and ventilation are interpreted strictly from the provided 2D plan envelope; unprovided floor level, surrounding buildings, window heights, and wind conditions cannot be inferred."
        )
    if data.get("reference_scenario"):
        brief["reference_scenario"] = deepcopy(data["reference_scenario"])
    return brief


def _parts(geom):
    if hasattr(geom, "geoms"):
        return [part for child in geom.geoms for part in _parts(child)]
    return [geom]


def _render(data: dict, destination: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from .rendering import draw_poly

    fig, ax = plt.subplots(figsize=(9, 9), facecolor="white")
    ax.set_aspect("equal")
    colors = {
        "living": "#e7d8b6",
        "kitchen": "#c7d5be",
        "bathroom": "#d5cde1",
        "balcony": "#dce3bd",
        "corridor": "#ece5d7",
    }
    labels = []
    for room in data["rooms"]:
        raw = room["raw_geometry"]
        geos = [room["geometry"]] if room["geometry"] else raw
        centers = []
        for geo in geos:
            g = shape(geo)
            if g.is_empty:
                continue
            color = colors.get(room["functions"][0], "#c5d6df")
            if g.is_valid:
                draw_poly(ax, g, color, alpha=0.82, edge="none")
                p = g.representative_point()
                centers.append((g.area, p.x, p.y))
            for part in _parts(g):
                if part.geom_type == "Polygon":
                    for ring in [part.exterior, *part.interiors]:
                        x, y = ring.xy
                        ax.plot(x, y, color="#26373d", linewidth=1.15)
                elif part.geom_type == "LineString":
                    ax.plot(*part.xy, color="#26373d", linewidth=1.15)
            if not g.is_valid:
                x0, y0, x1, y1 = g.bounds
                centers.append((0.0, (x0 + x1) / 2.0, (y0 + y1) / 2.0))
        if centers:
            _, x, y = max(centers)
            labels.append((x, y, room["id"] + "\n" + " / ".join(room["functions"])))

    def actual_cuts(opening):
        if opening.get("geometry_validity", {}).get("status") == "confirmed_unusable":
            return []
        aperture = opening.get("aperture", {})
        if aperture.get("verified_contacts"):
            return [shape(r["cut_geometry"]) for r in aperture["verified_contacts"]["components"]]
        return [shape(aperture["cut_geometry"])] if aperture else []

    cuts = [cut for o in data["openings"] for cut in actual_cuts(o)]
    for field in ["walls", "separators", "fixed_obstacles"]:
        for wall in data[field]:
            g = shape(wall["geometry"])
            if g.is_valid:
                for cut in cuts:
                    if cut.is_valid:
                        g = g.difference(cut)
            for part in _parts(g):
                if part.geom_type == "Polygon":
                    draw_poly(ax, part, "#26373d", edge="#26373d")
                elif part.geom_type in {"LineString", "LinearRing"}:
                    ax.plot(*part.xy, color="#26373d", linewidth=1.5)

    for opening in data["openings"]:
        if not opening.get("geometry"):
            continue
        unusable = opening.get("geometry_validity", {}).get("status") == "confirmed_unusable"
        for cut in actual_cuts(opening):
            if cut.is_valid:
                draw_poly(ax, cut, "white", edge="none")
        g = shape(opening["geometry"])
        color = "#2367bc" if opening["kind"] == "window" else "#c03932" if opening["kind"] == "door" else "#328478"
        if unusable:
            color = "#a8269a"
        contacts = opening.get("aperture", {}).get("verified_contacts")
        for part in _parts(g):
            if part.geom_type == "LineString":
                if not unusable and not contacts:
                    ax.plot(*part.xy, color="white", linewidth=4.0, solid_capstyle="butt")
                ax.plot(
                    *part.xy,
                    color=color,
                    linewidth=2.2,
                    solid_capstyle="butt",
                    linestyle="--" if unusable or contacts else "-",
                )
            elif part.geom_type == "Polygon":
                draw_poly(ax, part, "none", edge=color)
        if contacts and not unusable:
            for component in contacts["components"]:
                line = shape(component["axis_geometry"])
                ax.plot(*line.xy, color="white", linewidth=4.0, solid_capstyle="butt")
                ax.plot(*line.xy, color=color, linewidth=2.2, solid_capstyle="butt")
        if not g.is_empty:
            p = g.representative_point()
            ax.annotate(
                opening["id"] + (" (invalid)" if unusable else ""),
                (p.x, p.y),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7,
                color=color,
            )

    for opening in data.get("unresolved_opening_observations", []):
        g = shape(opening["geometry"])
        for part in _parts(g):
            if part.geom_type == "Polygon":
                ax.plot(*part.exterior.xy, color="#b36b00", linewidth=1.8, linestyle="--")
                for hole in part.interiors:
                    ax.plot(*hole.xy, color="#b36b00", linewidth=1.8, linestyle="--")
        if not g.is_empty:
            p = g.representative_point()
            ax.annotate(
                opening["id"] + " (unresolved)",
                (p.x, p.y),
                xytext=(4, 4),
                textcoords="offset points",
                fontsize=7,
                color="#b36b00",
            )

    for x, y, label in labels:
        ax.text(x, y, label, ha="center", va="center", fontsize=8.5, color="#182b33")

    ax.autoscale_view()
    ax.margins(0.08)
    if data["coordinates"]["y"] == "down":
        ax.invert_yaxis()
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_title("Anonymous residential plan", fontsize=12, pad=14)
    ax.tick_params(labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#d5d9dc")
    if data["openings"]:
        ax.legend(
            handles=[
                Line2D([0], [0], color="#c03932", lw=2, label="Door"),
                Line2D([0], [0], color="#2367bc", lw=2, label="Window"),
                Line2D([0], [0], color="#328478", lw=2, label="Open passage"),
            ],
            loc="upper center",
            bbox_to_anchor=(0.5, -0.08),
            ncol=3,
            frameon=False,
            fontsize=9,
        )
    fig.savefig(destination, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_context(packet: dict, dimension: str, output_dir: str | Path, *, reference_config: dict | None = None) -> dict:
    """Create the blind vector brief, full-precision geometry snapshot, and anonymous PNG rendering."""
    if dimension not in {"D3", "D4", "D5", "D6"}:
        raise ValueError("Subjective review supports only D3-D6")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    geometry, mapping_ids = _public_geometry(packet, dimension, reference_config=reference_config)
    brief = _brief(geometry)
    (output / "geometry.json").write_text(json.dumps(geometry, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (output / "brief.json").write_text(json.dumps(brief, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    _render(geometry, output / "layout.png")
    return {
        "brief": brief,
        "image_files": ["layout.png"],
        "unit_id_map": mapping_ids,
        "private_identity_terms": sorted(identity_values(packet)),
    }
