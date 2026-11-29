"""Shared blind anonymization for subjective review: preserve physical geometry while stripping identity metadata."""
from __future__ import annotations

import re
from preprocessing.geometry_rules import require

VERSION = "blind_evidence/1.0"
BLOCKED = {
    "gt", "ground_truth", "groundtruth", "case_id", "origin_task_id",
    "model", "model_name", "source_model", "generator", "generator_name",
    "source_identity", "raw_source", "source_path", "file_path", "filepath", "output_path",
    "packet_id", "matching_id", "objective_id", "model_id", "environment_model_id",
    "config_id", "bundle_id", "source", "source_file", "source_version", "source_id",
    "provenance", "basis", "input_digests", "context_sha256", "source_sha256",
    "configuration_path", "provision_ratio", "ratio", "local_capped_df_ratio",
    "allocation_certificate", "allocated_opening_area_m2", "award", "award_status",
    "reviewer", "ratings", "numerator", "denominator",
    "o1", "o2", "o3", "o4", "o5", "o6", "o7",
    "d1", "d2", "d3", "d4", "d5", "d6",
}
SEMANTIC = {
    "kind", "status", "type", "role", "functions", "function", "template",
    "criterion", "path_role", "visual_id", "scale_quality", "contact_policy",
    "target_policy", "invalid_reason", "geometry_status", "geometry_interpretation",
    "width_status", "opening_information", "opening_category",
    "source_geometry_completeness", "opening_resolution_status", "connections_status",
    "boundary_mode", "balcony_openness", "access", "unit", "y", "schema",
    "dimension", "reason", "reasons", "operability",
}
_STATIC_TEMPLATE_KEYS = {
    "instructions", "title", "scope", "images", "notes", "scale",
    "reference_scenario", "contact_note", "explanation", "interpretation",
}
_ANONYMIZED_ID_RE = re.compile(r"^[UOWCELBYX]\d{2,}$")
MAPPED_KEYS = {
    "units", "rooms", "functions", "functions_by_unit", "unit_results", "room_context",
    "source_to_unit", "unit_to_sources", "unit_components", "source_to_components",
}


def normalized(key: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", str(key)).lower()).strip("_")


def blocked(key: str) -> bool:
    k = normalized(key)
    return (
        k in BLOCKED
        or "score" in k
        or "ground_truth" in k
        or "model_identity" in k
        or k.startswith(("gt_", "model_"))
        or k.endswith(("_gt", "_model", "_basis"))
    )


def identity_values(value) -> set[str]:
    out: set[str] = set()
    if isinstance(value, dict):
        for k, v in value.items():
            if normalized(k) in {"model", "model_name", "source_model", "generator", "generator_name", "case_id"} and isinstance(v, str):
                out.add(v)
            elif isinstance(v, (dict, list)):
                out.update(identity_values(v))
    elif isinstance(value, list):
        for v in value:
            out.update(identity_values(v))
    return out


def redact(value, aliases: dict[str, str] | None = None, identities=(), _parent_key=None):
    aliases = aliases or {}
    if isinstance(value, dict):
        mapped = _parent_key in MAPPED_KEYS
        return {
            (aliases.get(k, k) if mapped else k): redact(v, aliases, identities, k)
            for k, v in value.items()
            if (mapped and k in aliases) or not blocked(k)
        }
    if isinstance(value, (list, tuple)):
        return [redact(v, aliases, identities, _parent_key) for v in value]
    if isinstance(value, str):
        if _parent_key in SEMANTIC or str(_parent_key).endswith("visual_id"):
            return value
        if value in aliases:
            return aliases[value]
        if re.search(r"(?:[A-Za-z]:[\\/]|file://|/(?:home|Users|mnt)/)", value):
            return "[redacted source path]"
        for identity in sorted(identities, key=len, reverse=True):
            if len(identity) >= 3:
                value = re.sub(re.escape(identity), "[redacted]", value, flags=re.IGNORECASE)
        for old, new in sorted(aliases.items(), key=lambda x: -len(x[0])):
            if len(old) >= 2:
                value = re.sub(r"(?<![\w])" + re.escape(old) + r"(?![\w])", new, value)
        return value
    return value


def assert_blind(value, identities, parent=None) -> None:
    """Verify no source identity strings leak into dynamic blind-review data fields.

    Static prompt/note templates, controlled semantic enums, and sequentially generated
    anonymous IDs (U01, O01, ...) are excluded so common English case IDs (e.g. 'plan',
    'layout', 'living', 'U01') never trigger false positives.
    """
    if isinstance(value, dict):
        for k, v in value.items():
            if k in _STATIC_TEMPLATE_KEYS:
                continue
            assert_blind(v, identities, k)
    elif isinstance(value, list):
        for v in value:
            assert_blind(v, identities, parent)
    elif isinstance(value, str):
        if parent in SEMANTIC or _ANONYMIZED_ID_RE.match(value):
            return
        for identity in identities:
            if len(identity) >= 3:
                require(
                    identity.casefold() not in value.casefold(),
                    "Blind review payload still contains a source identity token; rebuild the anonymous bundle",
                )
