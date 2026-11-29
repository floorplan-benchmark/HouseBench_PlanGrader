"""Combine per-case objective criteria (O1..OK) with one holistic subjective review item (S) for D3-D6."""
from __future__ import annotations

from copy import deepcopy
import math

from preprocessing.geometry_rules import require

from .open_review import PROTOCOL, VALIDATED_SCHEMA, deterministic_gate, objective_not_applicable_reason, validate_record

AGGREGATION = "objective_plus_open_review/1.0"
EXPECTED_OBJECTIVE_CRITERIA = {
    "D3": ("O1", "O2"),
    "D4": ("O1", "O2", "O3"),
    "D5": ("O1", "O2"),
    "D6": ("O1", "O2"),
}


def _finite_unit_score(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0.0 <= value <= 1.0


def summarize_with_subjective(
    obj: dict,
    objective_base: dict,
    subjective: dict | None,
    dimension: str,
) -> dict:
    """Combine verified objective metrics O1..OK with validated subjective score S using equal weights.

    Dimension formula (matching the paper):
      s = (5 / (K + 1)) * (sum_{k=1..K} O_k + S)
    where K is the count of applicable objective criteria (2 for D3/D5/D6 and door-free D4; 3 for door-capable D4).
    """
    expected_objectives = EXPECTED_OBJECTIVE_CRITERIA[dimension]
    require(set(obj["criteria"]) == set(expected_objectives), f"Incomplete objective criteria set for {dimension}")
    for key in expected_objectives:
        metric = obj["criteria"][key]
        value = metric["score"]
        require(value is None or _finite_unit_score(value), f"Objective score for {key} must be in [0, 1] or null")
        require((metric["status"] == "complete") == (value is not None), f"Objective status conflicts with score for {key}")

    out = deepcopy(objective_base)
    metric_summary: dict[str, dict] = {}
    obj_scores: list[float] = []
    for key in expected_objectives:
        entry = obj["criteria"][key]
        sc = float(entry["score"]) if _finite_unit_score(entry["score"]) else None
        row: dict = {"status": entry["status"], "score_0_1": sc}
        if entry.get("reason"):
            row["reason"] = entry["reason"]
        if entry.get("denominator") is not None:
            row["denominator"] = entry["denominator"]
        if entry.get("numerator") is not None:
            row["numerator"] = entry["numerator"]
        metric_summary[key] = row
        if entry["status"] == "complete" and sc is not None:
            obj_scores.append(sc)

    obj_mean_01 = (math.fsum(obj_scores) / len(obj_scores)) if obj_scores and all(
        obj["criteria"][k]["status"] in {"complete", "not_applicable"} for k in expected_objectives
    ) else None

    metric_summary["S"] = {"status": "not_evaluated", "score_0_1": None}
    subjective_info = None

    if subjective is not None:
        require(subjective.get("schema") == VALIDATED_SCHEMA, "Expected validated_open_review/1.0 record")
        normalized = validate_record(subjective)
        require(subjective.get("dimension") == dimension, f"Subjective review dimension mismatch: expected {dimension}")
        for key in ("packet_id", "matching_id", "objective_id"):
            require(
                bool(obj.get(key)) and subjective.get(key) == obj[key],
                f"Frozen {key} mismatch between objective result and subjective review",
            )
        s_val = float(normalized["S"]) if _finite_unit_score(normalized["S"]) else None
        metric_summary["S"] = {
            "status": subjective["status"],
            "score_0_1": s_val,
            "score_raw": subjective.get("score_raw"),
            "score_max": subjective.get("score_max"),
            "issue_count": subjective.get("issue_count"),
            "total_deduction": subjective.get("total_deduction"),
        }
        subjective_info = {
            "schema": subjective["schema"],
            "validation_id": subjective["validation_id"],
            "bundle_id": subjective["bundle_id"],
            "status": subjective["status"],
            "score_raw": subjective.get("score_raw"),
            "score_max": subjective.get("score_max"),
            "score_10": subjective.get("score_10"),
            "score_0_1": s_val,
            "score_0_5": round(5.0 * s_val, 4) if s_val is not None else None,
            "issue_count": subjective.get("issue_count"),
            "total_deduction": subjective.get("total_deduction"),
            "issues": deepcopy(subjective.get("issues", [])),
            "limitations": deepcopy(subjective.get("limitations", [])),
            "scoring_budget": deepcopy(subjective.get("scoring_budget")),
            "reviewer": deepcopy(subjective.get("reviewer")),
        }

    out.update(
        schema="dimension_result_open_review/1.0",
        aggregation_protocol=AGGREGATION,
        subjective_protocol=PROTOCOL,
        dimension=dimension,
        evaluation_mode="full",
        metric_summary=metric_summary,
        criteria_scores_0_1={k: v["score_0_1"] for k, v in metric_summary.items()},
        objective_score_0_1=float(obj_mean_01) if obj_mean_01 is not None else None,
        objective_score_0_5=round(5.0 * obj_mean_01, 4) if obj_mean_01 is not None else None,
        subjective_score_0_1=metric_summary["S"]["score_0_1"],
        subjective_score_0_5=(
            round(5.0 * metric_summary["S"]["score_0_1"], 4)
            if metric_summary["S"]["score_0_1"] is not None
            else None
        ),
        subjective_review=subjective_info,
    )

    obj_na_reason = objective_not_applicable_reason(obj, dimension)
    if obj_na_reason is not None:
        metric_summary["S"] = {"status": "not_applicable", "score_0_1": None}
        out["criteria_scores_0_1"]["S"] = None
        out["objective_score_0_1"] = None
        out["objective_score_0_5"] = None
        out["subjective_score_0_1"] = None
        out["subjective_score_0_5"] = None
        out["subjective_review"] = None
        out.update(
            status="not_applicable",
            score_0_1=None,
            score_0_5=None,
            reason=obj_na_reason,
            applicable_items=[],
        )
        return out

    gate_reason = deterministic_gate(obj, dimension)
    if gate_reason:
        entry_gate = gate_reason == "actual_entry_failed_all_unusable"
        metric_summary["S"] = {
            "status": "skipped_by_entry_failure" if entry_gate else "skipped_by_dimension_gate",
            "score_0_1": None,
        }
        out["criteria_scores_0_1"]["S"] = None
        out["subjective_review"] = None
        out.update(
            status="complete",
            score_0_1=0.0,
            score_0_5=0.0,
            objective_score_0_1=0.0,
            objective_score_0_5=0.0,
            subjective_score_0_1=None,
            subjective_score_0_5=None,
            reason=gate_reason,
            score_basis="deterministic_entry_failure" if entry_gate else "dimension_gate_override",
            applicable_items=[k for k in (*expected_objectives, "S") if metric_summary[k]["status"] != "not_applicable"],
        )
        return out

    active = [k for k in (*expected_objectives, "S") if metric_summary[k]["status"] != "not_applicable"]
    unresolved = [
        k for k in active
        if metric_summary[k]["status"] != "complete" or metric_summary[k]["score_0_1"] is None
    ]

    if dimension == "D6" and any(metric_summary[k]["status"] == "not_applicable" for k in expected_objectives):
        out.update(
            status="not_applicable",
            score_0_1=None,
            score_0_5=None,
            reason="not_all_three_criteria_applicable",
            applicable_items=active,
        )
        return out

    if not unresolved and active and metric_summary["S"]["status"] == "complete":
        mean_01 = math.fsum(metric_summary[k]["score_0_1"] for k in active) / len(active)
        out.update(
            status="complete",
            score_0_1=float(mean_01),
            score_0_5=round(5.0 * mean_01, 4),
            reason=None,
            score_basis="equal_weight_applicable_objectives_and_one_subjective",
            applicable_items=active,
        )
        return out

    reasons = []
    for k in unresolved:
        if k == "S":
            reasons.append("missing_subjective_review" if subjective is None else "subjective_review_not_evaluable")
        elif metric_summary[k].get("reason"):
            reasons.append(str(metric_summary[k]["reason"]))
        else:
            reasons.append(f"{k}_incomplete")
    out.update(
        status="scoring_precondition_failed",
        score_0_1=None,
        score_0_5=None,
        unresolved_metrics=unresolved,
        reason="; ".join(dict.fromkeys(reasons)) or "dimension_incomplete",
        applicable_items=active,
    )
    return out
