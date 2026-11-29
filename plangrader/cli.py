"""Command-line interface for HouseBench PlanGrader."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import zipfile

from preprocessing.geometry_rules import EvaluationError
from subjective_evaluation.client import JudgeConfig

from .runner import ALL_DIMENSIONS, evaluate_case, evaluate_submission


def _parse_dimensions(raw: str | None) -> tuple[str, ...]:
    if not raw or raw.strip().lower() == "all":
        return ALL_DIMENSIONS
    parts = [p.strip().upper() for p in raw.replace(",", " ").split() if p.strip()]
    invalid = [p for p in parts if p not in ALL_DIMENSIONS]
    if invalid:
        raise argparse.ArgumentTypeError(f"Unknown dimensions: {invalid}. Expected subset of {list(ALL_DIMENSIONS)}")
    return tuple(dict.fromkeys(parts))


def _parse_task_fields(raw: str | None) -> list[str] | None:
    if raw is None:
        return None
    stripped = raw.strip()
    if not stripped:
        return []
    return [p.strip() for p in stripped.replace(",", " ").split() if p.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="plangrader",
        description="HouseBench PlanGrader: Multi-dimensional objective and MLLM-as-a-judge evaluation for generated residential floor plans.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ev = sub.add_parser(
        "evaluate",
        help="Evaluate a single floor plan JSON or a submission archive/directory across D1-D6.",
    )
    src = ev.add_mutually_exclusive_group(required=True)
    src.add_argument(
        "--submission",
        type=Path,
        help="Path to a submission ZIP archive (e.g. submission.zip) or directory of generated floor plans.",
    )
    src.add_argument(
        "--generated",
        type=Path,
        help="Path to a single generated floor plan JSON file.",
    )
    ev.add_argument(
        "--tasks",
        "--task",
        dest="tasks",
        type=Path,
        default=None,
        help="Optional task brief JSON (single mode) or task archive/directory (batch mode) for D2.",
    )
    ev.add_argument(
        "--gt",
        type=Path,
        default=None,
        help="Optional ground-truth layout JSON (single mode) or GT archive/directory (batch mode) for D1.",
    )
    ev.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Output directory where evaluation artifacts, summary.json, and scores.csv are written.",
    )
    ev.add_argument(
        "--overwrite",
        action="store_true",
        help="Clear and overwrite an existing non-empty output directory.",
    )
    ev.add_argument(
        "--dimensions",
        type=_parse_dimensions,
        default=ALL_DIMENSIONS,
        help="Comma-separated dimensions to evaluate (default: D1,D2,D3,D4,D5,D6).",
    )
    ev.add_argument(
        "--input-condition",
        choices=["board1_graph_only", "board2_outline_only", "board3_outline_and_rooms"],
        default=None,
        help="Optional input condition track for D2 in single-file mode (auto-read from manifest.json in submission mode).",
    )
    ev.add_argument(
        "--used-task-fields",
        type=_parse_task_fields,
        default=None,
        help="Optional comma-separated list of task fields used by the generator in single-file mode (required for board1_graph_only and board3_outline_and_rooms).",
    )
    ev.add_argument(
        "--case-ids",
        nargs="+",
        default=None,
        help="Optional list of case IDs to evaluate in batch/submission mode.",
    )
    ev.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Number of parallel worker processes for batch evaluation (default: 1).",
    )
    ev.add_argument(
        "--json",
        action="store_true",
        help="Print the complete summary JSON to stdout instead of a compact table.",
    )

    # Optional MLLM subjective review (D3-D6)
    subj = ev.add_argument_group("subjective MLLM review (optional, D3-D6)")
    subj.add_argument(
        "--subjective",
        action="store_true",
        help="Enable blind MLLM-as-a-judge review for D3-D6 and combine with objective metrics (requires user API key).",
    )
    subj.add_argument(
        "--judge-model",
        default=None,
        help="Model name for subjective review (defaults to PLANGRADER_MODEL or OPENAI_MODEL).",
    )
    subj.add_argument(
        "--judge-base-url",
        default=None,
        help="OpenAI-compatible API base URL (defaults to PLANGRADER_BASE_URL, OPENAI_BASE_URL, or OpenAI).",
    )
    subj.add_argument(
        "--judge-api-style",
        choices=["chat_completions", "responses"],
        default="chat_completions",
        help="API wire format for the judge endpoint (default: chat_completions).",
    )
    subj.add_argument(
        "--judge-response-format",
        choices=["json_schema", "json_object", "none"],
        default="json_schema",
        help="Structured output mode for chat_completions (use json_object or none for providers that reject json_schema).",
    )
    subj.add_argument(
        "--judge-api-key-env",
        default=None,
        help="Environment variable name holding the API key (default: PLANGRADER_API_KEY then OPENAI_API_KEY).",
    )
    subj.add_argument(
        "--judge-reasoning-effort",
        choices=["low", "medium", "high"],
        default=None,
        help="Optional reasoning effort level for reasoning-capable judge models.",
    )
    subj.add_argument(
        "--judge-temperature",
        type=float,
        default=None,
        help="Optional sampling temperature for the judge model.",
    )
    subj.add_argument(
        "--judge-timeout",
        type=float,
        default=None,
        help="HTTP timeout in seconds per judge request (default: 600).",
    )
    subj.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="Optional .env file to load judge API credentials and model settings from.",
    )
    return parser


def _build_judge_config(args: argparse.Namespace) -> JudgeConfig | None:
    if not args.subjective:
        return None
    return JudgeConfig(
        model=args.judge_model,
        base_url=args.judge_base_url,
        api_style=args.judge_api_style,
        response_format=args.judge_response_format,
        api_key_env=args.judge_api_key_env,
        env_file=args.env_file,
        reasoning_effort=args.judge_reasoning_effort,
        temperature=args.judge_temperature,
        timeout_seconds=args.judge_timeout,
    )


def _print_single_summary(res: dict) -> None:
    mode = res.get("evaluation_mode", "objective_only")
    print(f"Case: {res['case_id']}  (status: {res['status']}, mode: {mode}, openings: {res['opening_category']})")
    for dim, entry in res["dimensions"].items():
        st = entry["status"]
        sc05 = entry.get("score_0_5")
        sc01 = entry.get("score_0_1")
        if st == "complete" and sc05 is not None:
            extra = ""
            if entry.get("evaluation_mode") == "full" and entry.get("subjective_score_0_1") is not None:
                sub = entry.get("subjective_review") or {}
                o_val = entry.get("objective_score_0_1")
                o_str = f"{o_val:.3f}" if o_val is not None else "--"
                extra = f"  [O={o_str}, S={entry['subjective_score_0_1']:.3f}, issues={sub.get('issue_count', 0)}]"
            print(f"  {dim}: {sc05:5.2f} / 5.00  ({sc01:.4f})  [{st}]{extra}")
        else:
            reason = f" ({entry['reason']})" if entry.get("reason") else ""
            print(f"  {dim}:   --          [{st}]{reason}")
    if res.get("failed_dimensions"):
        print(f"Failed dimensions: {', '.join(res['failed_dimensions'])}")
    included = ", ".join(res.get("overall_dimensions_included") or [])
    if mode == "full" and res.get("overall_0_5") is not None:
        print(f"PlanGrader Overall Mean ({included}): {res['overall_0_5']:.2f} / 5.00 ({res['overall_0_1']:.4f})")
        if res.get("objective_overall_0_5") is not None:
            print(f"Objective-Only Mean ({included}):     {res['objective_overall_0_5']:.2f} / 5.00 ({res['objective_overall_0_1']:.4f})")
    elif res.get("objective_overall_0_5") is not None:
        print(f"Objective Quality Mean ({included}): {res['objective_overall_0_5']:.2f} / 5.00 ({res['objective_overall_0_1']:.4f})")


def _print_batch_summary(res: dict) -> None:
    mode = res.get("evaluation_mode", "objective_only")
    print(
        f"Status: {res['status']}  (mode: {mode}, "
        f"{res['completed_cases']}/{res['total_cases']} completed, "
        f"{res.get('partial_cases', 0)} partial, "
        f"{res.get('failed_cases', 0)} failed, "
        f"{res['missing_generated_cases']} missing designs)"
    )
    for dim, agg in res["dimension_summary"].items():
        m05 = agg.get("mean_score_0_5")
        m01 = agg.get("mean_score_0_1")
        n = agg.get("completed_count", 0)
        if m05 is not None:
            print(f"  {dim}: {m05:5.2f} / 5.00  ({m01:.4f})  [n={n}]")
        else:
            print(f"  {dim}:   --          [n=0, statuses={agg.get('status_counts')}]")
    if mode == "full" and res.get("mean_overall_0_5") is not None:
        print(f"Mean PlanGrader Overall (evaluated cases): {res['mean_overall_0_5']:.2f} / 5.00 ({res['mean_overall_0_1']:.4f})")
        if res.get("missing_generated_cases", 0) > 0 and res.get("leaderboard_mean_overall_0_5") is not None:
            print(
                f"Leaderboard Mean (missing designs = 0 over {res['total_cases']} cases): "
                f"{res['leaderboard_mean_overall_0_5']:.2f} / 5.00 ({res['leaderboard_mean_overall_0_1']:.4f})"
            )
    elif res.get("mean_objective_overall_0_5") is not None:
        print(f"Mean Objective Quality (evaluated cases): {res['mean_objective_overall_0_5']:.2f} / 5.00 ({res['mean_objective_overall_0_1']:.4f})")
        if res.get("missing_generated_cases", 0) > 0 and res.get("leaderboard_mean_objective_overall_0_5") is not None:
            print(
                f"Leaderboard Mean (missing designs = 0 over {res['total_cases']} cases): "
                f"{res['leaderboard_mean_objective_overall_0_5']:.2f} / 5.00 ({res['leaderboard_mean_objective_overall_0_1']:.4f})"
            )


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "evaluate":
        try:
            judge_cfg = _build_judge_config(args)
            if args.generated is not None:
                res = evaluate_case(
                    args.generated,
                    task=args.tasks,
                    gt=args.gt,
                    output_dir=args.out,
                    dimensions=args.dimensions,
                    input_condition=args.input_condition,
                    used_task_fields=args.used_task_fields,
                    overwrite=args.overwrite,
                    subjective=args.subjective,
                    judge=judge_cfg,
                )
                if args.json:
                    print(json.dumps(res, indent=2))
                else:
                    _print_single_summary(res)
                return 0 if res.get("status") == "completed" else 2

            res = evaluate_submission(
                args.submission,
                tasks_path=args.tasks,
                gt_path=args.gt,
                output_dir=args.out,
                dimensions=args.dimensions,
                workers=args.workers,
                case_ids=args.case_ids,
                overwrite=args.overwrite,
                subjective=args.subjective,
                judge=judge_cfg,
            )
            if args.json:
                print(json.dumps(res, indent=2))
            else:
                _print_batch_summary(res)
            return 0 if res.get("status") == "completed" else 2
        except (EvaluationError, ValueError, FileExistsError, FileNotFoundError, zipfile.BadZipFile, OSError) as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
