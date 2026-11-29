"""Pure objective dimension summarization for D3-D6 metrics."""
from __future__ import annotations

from copy import deepcopy
import math

EXPECTED_OBJECTIVE_CRITERIA = {
    "D3": ("O1", "O2"),
    "D4": ("O1", "O2", "O3"),
    "D5": ("O1", "O2"),
    "D6": ("O1", "O2"),
}


def _finite_unit_score(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value) and 0.0 <= value <= 1.0


def summarize_objective(objective_result: dict, base: dict, dimension: str) -> dict:
    """Summarize an objective D3-D6 result into normalized 0-1 and 0-5 scores."""
    out = deepcopy(base)
    out["dimension"] = dimension
    out["evaluation_mode"] = "objective_only"

    raw_status = objective_result.get("status")
    criteria = objective_result.get("criteria", {})
    expected = EXPECTED_OBJECTIVE_CRITERIA[dimension]

    metric_summary = {}
    scores = []
    unresolved = []
    for key in expected:
        entry = criteria.get(key, {})
        st = entry.get("status", "not_evaluated")
        sc = entry.get("score")
        row = {"status": st, "score_0_1": float(sc) if _finite_unit_score(sc) else None}
        if entry.get("reason"):
            row["reason"] = entry["reason"]
        if entry.get("denominator") is not None:
            row["denominator"] = entry["denominator"]
        if entry.get("numerator") is not None:
            row["numerator"] = entry["numerator"]
        metric_summary[key] = row
        if st == "complete" and row["score_0_1"] is not None:
            scores.append(row["score_0_1"])
        elif st != "not_applicable":
            unresolved.append(key)

    out["metric_summary"] = metric_summary
    out["criteria_scores_0_1"] = {k: v["score_0_1"] for k, v in metric_summary.items()}

    if raw_status == "not_applicable" or (not scores and not unresolved):
        out["status"] = "not_applicable"
        out["score_0_1"] = None
        out["score_0_5"] = None
        out["reason"] = objective_result.get("reason") or (
            objective_result.get("applicability", {}).get("reason")
            if isinstance(objective_result.get("applicability"), dict)
            else None
        ) or "dimension_not_applicable"
        return out

    if dimension == "D6" and not unresolved and any(metric_summary[k]["status"] == "not_applicable" for k in expected):
        out["status"] = "not_applicable"
        out["score_0_1"] = None
        out["score_0_5"] = None
        out["reason"] = "not_all_d6_criteria_applicable"
        return out

    gate = objective_result.get("dimension_gate") or {}
    if gate.get("triggered"):
        out["status"] = "complete"
        out["score_0_1"] = 0.0
        out["score_0_5"] = 0.0
        out["reason"] = gate.get("reason")
        return out

    if not unresolved and scores:
        mean_01 = math.fsum(scores) / len(scores)
        out["status"] = "complete"
        out["score_0_1"] = float(mean_01)
        out["score_0_5"] = round(5.0 * mean_01, 4)
        out["reason"] = None
        return out

    out["status"] = "partial" if scores else (raw_status or "scoring_precondition_failed")
    out["score_0_1"] = None
    out["score_0_5"] = None
    out["unresolved_metrics"] = unresolved
    reasons = [metric_summary[k].get("reason") for k in unresolved if metric_summary[k].get("reason")]
    if objective_result.get("reason"):
        reasons.append(str(objective_result["reason"]))
    out["reason"] = "; ".join(dict.fromkeys(reasons)) or "objective_metrics_incomplete"
    return out
