"""Holistic one-pass subjective review per dimension (D3-D6): blind bundle sealing, strict validation, and deterministic scoring."""
from __future__ import annotations

import base64
from copy import deepcopy
import hashlib
import html
import importlib
import json
import math
from pathlib import Path
import re

from preprocessing.frozen import digest
from preprocessing.geometry_rules import EvaluationError, require
from preprocessing.storage import read, write_once

from .anonymization import assert_blind
from .prompts import (
    BUDGET,
    D4_NO_OPENINGS_SCOPE_NOTE,
    DIMENSION_NOTES,
    DIMENSIONS,
    PROMPT_TEMPLATE,
    VERSION as HOLISTIC,
    compute_budget,
    validate_budget,
)

ROOT = Path(__file__).resolve().parent
POLICY_PATH = ROOT / "open_review_policy.json"
PROTOCOL = "open_review/1.0"
BUNDLE_SCHEMA = "open_review_bundle/1.0"
VALIDATED_SCHEMA = "validated_open_review/1.0"
VARIABLE_DEDUCTION = "reviewer_selects_1_or_2/1.0"
PROMPT_ONLY = "prompt_only/1.0"

_UNITS = {
    "D3": "room_units",
    "D4": "organization_units",
    "D5": "circulation_units",
    "D6": "environment_units",
}
_REVIEWER_TYPES = {"human", "assistant_manual", "openai_api", "openai_compatible_api", "custom_judge"}


def objective_not_applicable_reason(obj: dict | None, dimension: str) -> str | None:
    """Return a non-applicable reason when objective criteria preclude scoring this dimension."""
    if not isinstance(obj, dict) or not obj:
        return None
    if obj.get("status") == "not_applicable":
        return obj.get("reason") or "dimension_not_applicable"
    if dimension == "D5" and not obj.get("applicability", {}).get("applicable", True):
        return obj.get("applicability", {}).get("reason") or "dimension_not_applicable"
    criteria = obj.get("criteria")
    if isinstance(criteria, dict) and criteria:
        statuses = [v.get("status") for v in criteria.values() if isinstance(v, dict)]
        if statuses and all(s == "not_applicable" for s in statuses):
            return "all_objective_criteria_not_applicable"
        if dimension == "D6" and any(s == "not_applicable" for s in statuses):
            return "not_all_three_criteria_applicable"
    return None


def deterministic_gate(obj: dict, dimension: str) -> str | None:
    """Return the frozen whole-dimension zero-gate reason, or None if subjective review should proceed."""
    if objective_not_applicable_reason(obj, dimension) is not None:
        return None
    quality = obj.get("dimension_gate") or {}
    if quality.get("triggered"):
        return quality.get("reason") or "dimension_quality_gate"
    entry = obj.get("entry_result") or {}
    if dimension == "D5" and entry.get("status") == "fail" and entry.get("all_unusable") is True:
        return "actual_entry_failed_all_unusable"
    return None


def policy_config(policy: dict | None = None) -> dict:
    value = read(POLICY_PATH) if policy is None else deepcopy(policy)
    require(isinstance(value, dict), "Subjective review policy must be a JSON object")
    require(value.get("version") == PROTOCOL and value.get("starting_score") == 10, "Subjective review policy requires open_review/1.0 and starting_score=10")
    require(value.get("review_structure") == HOLISTIC, "Subjective review requires review_structure='holistic_defects/1.0'")
    require(value.get("score_budget") == BUDGET, "Subjective review requires score_budget='capped_two_per_room/1.0'")
    require(
        value.get("scoring_revision") == VARIABLE_DEDUCTION and value.get("allowed_deductions") == [1, 2],
        "Subjective review requires scoring_revision='reviewer_selects_1_or_2/1.0' with allowed_deductions=[1, 2]",
    )
    require(value.get("guidance_mode") == PROMPT_ONLY, "Subjective review requires guidance_mode='prompt_only/1.0'")
    door_tol = value.get("door_width_tolerance_m")
    require(isinstance(door_tol, (int, float)) and not isinstance(door_tol, bool) and 0 < door_tol < 2, "Invalid door_width_tolerance_m in policy")
    max_tok = value.get("max_output_tokens")
    require(max_tok is None or (type(max_tok) is int and max_tok > 0), "max_output_tokens must be a positive integer or null")
    timeout = value.get("timeout_seconds", 600)
    require(type(timeout) in {int, float} and math.isfinite(timeout) and timeout > 0, "timeout_seconds must be a positive finite number")
    return value


def inferred_gate(packet: dict, dimension: str) -> str | None:
    """Check deterministic whole-dwelling quality gates directly from a frozen units packet."""
    integrity = packet.get("dwelling_integrity") or {}
    if integrity.get("quality_gate", {}).get("triggered"):
        return integrity["quality_gate"].get("reason") or "dimension_quality_gate"
    if dimension == "D3":
        from D3_room_rationality.evaluator import room_count_gate
        from preprocessing.spatial_validity import check

        report = check(
            packet["units"],
            packet["coordinates"],
            packet.get("spatial_context"),
            packet.get("source_validity_config"),
        )
        require(
            not any(v["status"] == "unknown" for v in report["units"].values()),
            "Spatial validity context is undetermined; cannot apply room-count gate",
            code="scoring_precondition_failed",
        )
        rule = room_count_gate(report)
        if rule["triggered"]:
            return rule["reason"]
    return None


def build_review_bundle(
    packet: dict,
    objective: dict | None,
    dimension: str,
    output: str | Path,
    *,
    policy: dict | None = None,
) -> dict:
    """Prepare and seal a blind review bundle (context PNG, vector brief, prompt, and digests) for D3-D6."""
    require(dimension in DIMENSIONS, f"Subjective review supports only D3-D6 (got {dimension!r})")
    importlib.import_module("preprocessing." + _UNITS[dimension]).validate(packet)
    if objective is not None:
        require(
            objective.get("objective_id") == digest({k: v for k, v in objective.items() if k != "objective_id"}),
            "Objective result digest mismatch; refusing to bind modified objective artifact",
        )
        for key in ("packet_id", "matching_id"):
            require(packet[key] == objective.get(key), f"Frozen {key} mismatch between units packet and objective result")

    out_dir = Path(output).resolve()
    require(not out_dir.is_relative_to(ROOT), "Subjective review output must be placed outside the source directory")
    require(not out_dir.exists() or not any(out_dir.iterdir()), "Review bundle output directory must be new or empty")

    cfg = policy_config(policy)
    obj = objective or {}
    score_budget = compute_budget(packet)

    obj_na_reason = objective_not_applicable_reason(obj, dimension)
    category = packet.get("opening_category")
    opening_na = (dimension == "D5" and category == "none") or (dimension == "D6" and category in {"none", "doors"})
    opening_na = opening_na or (
        dimension == "D5" and packet.get("circulation_context", {}).get("opening_scope") in {"entry_only", "none"}
    )
    unavailable = obj_na_reason is not None or opening_na
    reason = deterministic_gate(obj, dimension) if objective is not None else inferred_gate(packet, dimension)
    if not unavailable and not reason and score_budget["room_count"] < 2:
        reason = "fewer_than_two_declared_rooms"
    require(
        not (dimension == "D5" and objective is None and not unavailable and not reason),
        "D5 subjective review requires the paired objective result so entry-failure gating remains consistent; objective scores are never sent to the reviewer",
    )

    status = "not_applicable" if unavailable else ("skipped_by_dimension_gate" if reason else "ready")
    context: dict = {"unit_id_map": {}, "private_identity_terms": []}
    images: list[str] = []
    image_hashes: dict[str, str] = {}
    artifacts: dict[str, str] = {}
    optional_geometry: str | None = None
    requests: list[dict] = []

    if status == "ready":
        from .context import build_context

        context = build_context(
            packet,
            dimension,
            out_dir / "context",
            reference_config=obj.get("config") if dimension == "D6" else None,
        )
        images = ["context/" + f for f in context["image_files"]]
        image_hashes = {name: hashlib.sha256((out_dir / name).read_bytes()).hexdigest() for name in images}
        optional_geometry = "context/geometry.json"
        artifacts = {
            name: hashlib.sha256((out_dir / name).read_bytes()).hexdigest()
            for name in ["context/geometry.json", "context/brief.json", *images]
        }
        title, scope = DIMENSIONS[dimension]
        if dimension == "D4" and category == "none":
            scope = scope + D4_NO_OPENINGS_SCOPE_NOTE
        instructions = (
            PROMPT_TEMPLATE.format(door_width=cfg["door_width_tolerance_m"])
            + "\nDimension focus ("
            + dimension
            + " - "
            + title
            + "): "
            + DIMENSION_NOTES[dimension]
        )
        request = {
            "dimension": dimension,
            "title": title,
            "scope": scope,
            "instructions": instructions,
            "brief": context["brief"],
            "images": images,
        }
        assert_blind(request, context["private_identity_terms"])
        request["request_id"] = digest(request)
        requests = [request]
        write_once(out_dir / "request.json", request)
        (out_dir / "prompt.txt").write_text(
            f"{request['instructions']}\n\nDimension: {title}.\nScope: {scope}\n",
            encoding="utf-8",
        )

    bundle = {
        "schema": BUNDLE_SCHEMA,
        "protocol": PROTOCOL,
        "dimension": dimension,
        "status": status,
        "reason": (obj_na_reason or "opening_capability_not_applicable") if unavailable else reason,
        "packet_id": packet["packet_id"],
        "matching_id": packet["matching_id"],
        "objective_id": obj.get("objective_id"),
        "policy": cfg,
        "policy_sha256": digest(cfg),
        "requests": requests,
        "image_sha256": image_hashes,
        "unit_id_map": context["unit_id_map"],
        "private_identity_terms": context["private_identity_terms"],
        "optional_geometry": optional_geometry,
        "artifacts_sha256": artifacts,
        "scoring_budget": score_budget,
        "score_policy": "M=min(10,2N);S=max(0,M-sum_deduplicated_deductions)/M",
    }
    bundle["bundle_id"] = digest(bundle)
    write_once(out_dir / "bundle.json", bundle)
    return bundle


def validate_bundle(bundle: dict) -> None:
    require(isinstance(bundle, dict) and bundle.get("schema") == BUNDLE_SCHEMA and bundle.get("protocol") == PROTOCOL, "Unsupported or invalid subjective review bundle")
    require(bundle.get("bundle_id") == digest({k: v for k, v in bundle.items() if k != "bundle_id"}), "Subjective review bundle digest mismatch")
    require(
        bundle.get("dimension") in DIMENSIONS and bundle.get("status") in {"ready", "not_applicable", "skipped_by_dimension_gate"},
        "Invalid bundle dimension or status",
    )
    policy_config(bundle["policy"])
    require(bundle["policy_sha256"] == digest(bundle["policy"]), "Bundle policy digest mismatch")
    validate_budget(bundle.get("scoring_budget"), bundle["status"] == "ready")
    expected = 1 if bundle["status"] == "ready" else 0
    require(len(bundle.get("requests", [])) == expected, "Bundle must contain exactly one request when ready and zero otherwise")
    for request in bundle["requests"]:
        require(request.get("request_id") == digest({k: v for k, v in request.items() if k != "request_id"}), "Review request digest mismatch")
        require(request.get("dimension") == bundle["dimension"], "Request dimension does not match bundle")
        assert_blind(request, bundle.get("private_identity_terms", []))


def verify_artifacts(bundle: dict, base: str | Path) -> None:
    """Verify SHA-256 digests of all public bundle files before sending to a reviewer."""
    root = Path(base).resolve()
    for name, expected in bundle.get("artifacts_sha256", bundle.get("image_sha256", {})).items():
        path = (root / name).resolve()
        require(path.is_relative_to(root), f"Artifact path escapes bundle directory: {name}")
        require(path.is_file(), f"Missing bundle artifact: {name}")
        require(hashlib.sha256(path.read_bytes()).hexdigest() == expected, f"Artifact digest mismatch: {name}")


def output_schema() -> dict:
    """Return the strict JSON Schema enforced on MLLM reviewer responses."""
    return {
        "type": "object",
        "properties": {
            "status": {"type": "string", "enum": ["complete", "not_evaluable"]},
            "issues": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "location": {"type": "string"},
                        "deduction": {"type": "integer", "enum": [1, 2]},
                        "reason": {"type": "string"},
                    },
                    "required": ["location", "deduction", "reason"],
                    "additionalProperties": False,
                },
            },
            "limitations": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["status", "issues", "limitations"],
        "additionalProperties": False,
    }


def validate_review_schema(raw: object) -> None:
    """Strict built-in JSON Schema validator for reviewer outputs (no external schema dependency)."""
    require(isinstance(raw, dict), "Reviewer response must be a JSON object")
    expected_top = {"status", "issues", "limitations"}
    extra_top = sorted(set(raw) - expected_top)
    missing_top = sorted(expected_top - set(raw))
    require(not missing_top and not extra_top, f"Reviewer JSON keys mismatch (missing={missing_top}, extra={extra_top})")
    require(raw["status"] in {"complete", "not_evaluable"}, f"Invalid review status: {raw['status']!r}")
    require(isinstance(raw["issues"], list), "'issues' must be a list")
    require(isinstance(raw["limitations"], list), "'limitations' must be a list")
    for idx, item in enumerate(raw["limitations"]):
        require(isinstance(item, str), f"limitations[{idx}] must be a string")
    expected_issue = {"location", "deduction", "reason"}
    for idx, row in enumerate(raw["issues"]):
        require(isinstance(row, dict), f"issues[{idx}] must be an object")
        extra_i = sorted(set(row) - expected_issue)
        missing_i = sorted(expected_issue - set(row))
        require(not missing_i and not extra_i, f"issues[{idx}] keys mismatch (missing={missing_i}, extra={extra_i})")
        require(isinstance(row["location"], str), f"issues[{idx}].location must be a string")
        require(isinstance(row["reason"], str), f"issues[{idx}].reason must be a string")
        require(type(row["deduction"]) is int and row["deduction"] in {1, 2}, f"issues[{idx}].deduction must be integer 1 or 2")


def _verified_images_base64(bundle: dict, base: str | Path) -> list[str]:
    root = Path(base).resolve()
    encoded: list[str] = []
    for name in bundle["requests"][0]["images"]:
        path = (root / name).resolve()
        require(path.is_relative_to(root), f"Review image path escapes bundle directory: {name}")
        raw = path.read_bytes()
        require(hashlib.sha256(raw).hexdigest() == bundle["image_sha256"][name], f"Anonymous image digest mismatch: {name}")
        encoded.append("data:image/png;base64," + base64.b64encode(raw).decode("ascii"))
    return encoded


def build_chat_completions_payload(
    bundle: dict,
    base: str | Path,
    model: str,
    *,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
    response_format: str = "json_schema",
) -> dict:
    """Build an OpenAI-compatible /v1/chat/completions payload with high-detail images."""
    validate_bundle(bundle)
    require(bundle["status"] == "ready", "Bundle is not ready for subjective review", code="evaluation_skipped")
    require(
        response_format in {"json_schema", "json_object", "none"},
        f"Unsupported response_format {response_format!r}; expected 'json_schema', 'json_object', or 'none'",
    )
    verify_artifacts(bundle, base)
    request = bundle["requests"][0]
    public = {k: request[k] for k in ("dimension", "title", "scope", "brief")}
    user_content: list[dict] = [
        {"type": "text", "text": json.dumps(public, ensure_ascii=False, separators=(",", ":"))}
    ]
    for data_uri in _verified_images_base64(bundle, base):
        user_content.append({"type": "image_url", "image_url": {"url": data_uri, "detail": "high"}})

    payload: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": request["instructions"]},
            {"role": "user", "content": user_content},
        ],
    }
    if response_format == "json_schema":
        payload["response_format"] = {
            "type": "json_schema",
            "json_schema": {
                "name": "open_architectural_review",
                "strict": True,
                "schema": output_schema(),
            },
        }
    elif response_format == "json_object":
        payload["response_format"] = {"type": "json_object"}
    if temperature is not None:
        payload["temperature"] = float(temperature)
    if reasoning_effort is not None:
        payload["reasoning_effort"] = reasoning_effort
    if bundle["policy"].get("max_output_tokens") is not None:
        payload["max_completion_tokens"] = bundle["policy"]["max_output_tokens"]
    return payload


def build_responses_payload(
    bundle: dict,
    base: str | Path,
    model: str,
    *,
    temperature: float | None = None,
    reasoning_effort: str | None = None,
) -> dict:
    """Build an OpenAI Responses API (/v1/responses) payload with high-detail images and strict JSON schema."""
    validate_bundle(bundle)
    require(bundle["status"] == "ready", "Bundle is not ready for subjective review", code="evaluation_skipped")
    verify_artifacts(bundle, base)
    request = bundle["requests"][0]
    public = {k: request[k] for k in ("dimension", "title", "scope", "brief")}
    user_content: list[dict] = [
        {"type": "input_text", "text": json.dumps(public, ensure_ascii=False, separators=(",", ":"))}
    ]
    for data_uri in _verified_images_base64(bundle, base):
        user_content.append({"type": "input_image", "image_url": data_uri, "detail": "high"})

    payload: dict = {
        "model": model,
        "input": [
            {"role": "system", "content": request["instructions"]},
            {"role": "user", "content": user_content},
        ],
        "text": {
            "format": {
                "type": "json_schema",
                "name": "open_architectural_review",
                "strict": True,
                "schema": output_schema(),
            }
        },
        "store": False,
    }
    if temperature is not None:
        payload["temperature"] = float(temperature)
    if reasoning_effort is not None:
        payload["reasoning"] = {"effort": reasoning_effort}
    if bundle["policy"].get("max_output_tokens") is not None:
        payload["max_output_tokens"] = bundle["policy"]["max_output_tokens"]
    return payload


def _dedup_key(value: str) -> str:
    return re.sub(r"[\W_]+", "", value.casefold())


def validate_review(bundle: dict, raw: dict, reviewer: dict) -> dict:
    """Validate raw reviewer JSON against a frozen bundle, deduplicate exact duplicates, and compute S."""
    validate_bundle(bundle)
    require(bundle["status"] == "ready", "Skipped or inapplicable dimensions cannot accept a subjective review", code="evaluation_skipped")
    require(
        isinstance(reviewer, dict) and reviewer.get("type") in _REVIEWER_TYPES and bool(reviewer.get("name")),
        "Reviewer metadata must declare a supported type and non-empty name",
    )
    validate_review_schema(raw)

    issues: list[dict] = []
    seen: dict[tuple[str, str], int] = {}
    duplicates: list[int] = []
    for index, row in enumerate(raw["issues"]):
        loc = row["location"].strip()
        reason = row["reason"].strip()
        require(bool(loc) and bool(reason), "Each defect issue must include non-empty location and reason")
        deduction = row["deduction"]
        require(type(deduction) is int and deduction in {1, 2}, "Each issue deduction must be integer 1 or 2")
        key = (_dedup_key(loc), _dedup_key(reason))
        if key in seen:
            require(seen[key] == deduction, "Duplicate defect entry specifies a conflicting deduction value")
            duplicates.append(index)
            continue
        seen[key] = deduction
        issues.append({"location": loc, "reason": reason, "deduction": deduction})

    if raw["status"] == "not_evaluable":
        require(
            any(v.strip() for v in raw["limitations"]),
            "status='not_evaluable' requires at least one non-empty explanation in 'limitations'",
        )

    total = sum(i["deduction"] for i in issues)
    maximum = validate_budget(bundle["scoring_budget"], True)
    complete = raw["status"] == "complete"
    score = max(0, maximum - total) if complete else None

    value = {
        "schema": VALIDATED_SCHEMA,
        "protocol": PROTOCOL,
        "dimension": bundle["dimension"],
        "packet_id": bundle["packet_id"],
        "matching_id": bundle["matching_id"],
        "objective_id": bundle["objective_id"],
        "bundle_id": bundle["bundle_id"],
        "policy_sha256": bundle["policy_sha256"],
        "status": "complete" if complete else "scoring_precondition_failed",
        "review_structure": HOLISTIC,
        "scoring_revision": VARIABLE_DEDUCTION,
        "scoring_budget": deepcopy(bundle["scoring_budget"]),
        "score_raw": score,
        "score_max": maximum,
        "score_10": (10.0 * (score / maximum)) if complete else None,
        "score_01": (score / maximum) if complete else None,
        "issue_count": len(issues),
        "total_deduction": total,
        "issues": issues,
        "limitations": deepcopy(raw["limitations"]),
        "reviewer": deepcopy(reviewer),
        "raw_sha256": digest(raw),
        "deduplication": {
            "exact_duplicate_indices_removed": duplicates,
            "semantic_deduplication": "performed_by_reviewer_not_proven_by_string_validation",
        },
        "interpretation": "no_identified_defect_is_not_engineering_certification;partial_information_is_reported_in_limitations",
    }
    value["validation_id"] = digest(value)
    return value


def validate_record(value: dict) -> dict[str, float | None]:
    """Re-verify the cryptographic digest and arithmetic invariants of a validated subjective record."""
    require(isinstance(value, dict) and value.get("schema") == VALIDATED_SCHEMA and value.get("protocol") == PROTOCOL, "Invalid validated subjective review schema")
    require(value.get("validation_id") == digest({k: v for k, v in value.items() if k != "validation_id"}), "Validated subjective record digest mismatch")
    require(value.get("dimension") in DIMENSIONS, "Invalid subjective review dimension")
    require(value.get("review_structure") == HOLISTIC and value.get("scoring_revision") == VARIABLE_DEDUCTION, "Unsupported subjective review structure or scoring revision")

    issues = value.get("issues", [])
    require(
        value.get("issue_count") == len(issues)
        and all(
            type(i.get("deduction")) is int
            and i["deduction"] in {1, 2}
            and isinstance(i.get("location"), str) and i["location"].strip()
            and isinstance(i.get("reason"), str) and i["reason"].strip()
            for i in issues
        ),
        "Invalid issue count or issue entries in subjective record",
    )
    total = sum(i["deduction"] for i in issues)
    require(value.get("total_deduction") == total, "Total deduction mismatch in subjective record")
    require(len({(_dedup_key(i["location"]), _dedup_key(i["reason"])) for i in issues}) == len(issues), "Duplicate defect entries found in validated subjective record")

    maximum = validate_budget(value.get("scoring_budget"), True)
    if value.get("status") == "complete":
        expected = max(0, maximum - total)
        require(
            value.get("score_raw") == expected
            and value.get("score_max") == maximum
            and value.get("score_01") == expected / maximum
            and value.get("score_10") == 10.0 * (expected / maximum),
            "Subjective score does not match deterministic budget deduction formula",
        )
    else:
        require(
            value.get("status") == "scoring_precondition_failed"
            and value.get("score_raw") is None
            and value.get("score_max") == maximum
            and value.get("score_10") is None
            and value.get("score_01") is None,
            "Incomplete subjective review must keep score fields null",
        )
        require(any(isinstance(v, str) and v.strip() for v in value.get("limitations", [])), "Incomplete subjective review must state limitations")
    return {"S": value["score_01"]}


def write_report(value: dict, path: str | Path) -> None:
    """Write a self-contained English HTML audit report for a validated subjective review."""
    validate_record(value)
    esc = lambda x: html.escape(str(x))
    rows = "".join(
        f"<tr><td>{esc(r['location'])}</td><td>{esc(r['reason'])}</td><td>-{r['deduction']}</td></tr>"
        for r in value["issues"]
    )
    if not rows:
        rows = "<tr><td colspan='3'><em>No defects identified.</em></td></tr>"
    if value["score_raw"] is None:
        score_text = "Not evaluable"
    else:
        score_text = f"{value['score_raw']}/{value['score_max']} (normalized {value['score_01']:.4f}, {5.0 * value['score_01']:.2f}/5.00)"
    limitations_html = ""
    if value.get("limitations"):
        limitations_html = "<h2>Limitations</h2><ul>" + "".join(f"<li>{esc(x)}</li>" for x in value["limitations"]) + "</ul>"
    title = DIMENSIONS[value["dimension"]][0]
    reviewer_name = esc(value.get("reviewer", {}).get("name", "unknown"))
    body = (
        "<!doctype html><meta charset='utf-8'>"
        f"<title>PlanGrader Review - {esc(value['dimension'])} {esc(title)}</title>"
        "<style>body{font:16px/1.6 system-ui,-apple-system,sans-serif;max-width:960px;margin:36px auto;padding:0 20px;color:#1f2937}"
        "h1{font-size:24px;margin-bottom:4px}p.meta{color:#4b5563;margin-top:0}"
        "table{width:100%;border-collapse:collapse;margin-top:16px}"
        "th,td{padding:10px 12px;border-bottom:1px solid #e5e7eb;text-align:left;vertical-align:top}"
        "th{background:#f9fafb;font-weight:600}</style>"
        f"<h1>{esc(value['dimension'])}: {esc(title)} &mdash; {esc(score_text)}</h1>"
        f"<p class='meta'>Reviewer: {reviewer_name} &middot; Issues: {value['issue_count']} &middot; Total deduction: {value['total_deduction']}</p>"
        "<table><thead><tr><th>Location</th><th>Defect &amp; Daily-Use Impact</th><th>Deduction</th></tr></thead>"
        f"<tbody>{rows}</tbody></table>"
        f"{limitations_html}"
    )
    Path(path).write_text(body, encoding="utf-8")
