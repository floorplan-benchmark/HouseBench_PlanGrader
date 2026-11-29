"""Standalone CLI for decoupled blind subjective review (prepare, judge, validate)."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from preprocessing.geometry_rules import EvaluationError, require
from preprocessing.storage import read, write_once


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m subjective_evaluation",
        description="HouseBench PlanGrader blind subjective review (D3-D6).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    prep = sub.add_parser("prepare", help="Build a sealed anonymous review bundle for one dimension (D3-D6).")
    prep.add_argument("--dimension", choices=["D3", "D4", "D5", "D6"], required=True)
    prep.add_argument("--units", type=Path, required=True, help="Path to frozen units.json.")
    prep.add_argument("--objective", type=Path, default=None, help="Path to frozen objective JSON (required for D5).")
    prep.add_argument("--policy", type=Path, default=None, help="Optional policy JSON override.")
    prep.add_argument("--output", type=Path, required=True, help="New output directory for the sealed bundle.")

    judge_p = sub.add_parser("judge", help="Call an OpenAI-compatible multimodal LLM on a prepared bundle.json.")
    judge_p.add_argument("--bundle", type=Path, required=True, help="Path to prepared bundle.json.")
    judge_p.add_argument("--output", type=Path, required=True, help="New output directory for judge response and validated score.")
    judge_p.add_argument("--model", default=None, help="Model name (defaults to PLANGRADER_MODEL or OPENAI_MODEL).")
    judge_p.add_argument("--base-url", default=None, help="OpenAI-compatible base URL (defaults to OPENAI_BASE_URL or OpenAI).")
    judge_p.add_argument("--api-style", choices=["chat_completions", "responses"], default="chat_completions")
    judge_p.add_argument(
        "--response-format",
        choices=["json_schema", "json_object", "none"],
        default="json_schema",
        help="Structured output mode for chat_completions (use json_object or none for providers that reject json_schema).",
    )
    judge_p.add_argument("--api-key-env", default=None, help="Environment variable holding the API key.")
    judge_p.add_argument("--env-file", type=Path, default=None, help="Optional .env file for judge configuration.")
    judge_p.add_argument("--reasoning-effort", choices=["low", "medium", "high"], default=None)
    judge_p.add_argument("--temperature", type=float, default=None)
    judge_p.add_argument("--timeout", type=float, default=None)

    val = sub.add_parser("validate", help="Validate an external or human review JSON against a prepared bundle.")
    val.add_argument("--bundle", type=Path, required=True, help="Path to prepared bundle.json.")
    val.add_argument("--review", type=Path, required=True, help="Path to raw review JSON ({status, issues, limitations}).")
    val.add_argument("--reviewer", required=True, help="Reviewer identifier.")
    val.add_argument("--reviewer-type", choices=["human", "assistant_manual", "custom_judge"], default="human")
    val.add_argument("--output", type=Path, required=True, help="Output path for validated.json (writes sibling .html report).")

    args = parser.parse_args(argv)
    try:
        require(
            not args.output.resolve().is_relative_to(Path(__file__).resolve().parent),
            "Output path must be outside the subjective_evaluation source directory",
        )

        if args.command == "prepare":
            from subjective_evaluation.open_review import build_review_bundle

            bundle = build_review_bundle(
                read(args.units),
                read(args.objective) if args.objective else None,
                args.dimension,
                args.output,
                policy=read(args.policy) if args.policy else None,
            )
            print(f"Prepared {bundle['dimension']} bundle: status={bundle['status']} bundle_id={bundle['bundle_id'][:12]}")
            return 0

        if args.command == "judge":
            from subjective_evaluation.client import JudgeConfig, OpenAICompatibleJudge

            cfg = JudgeConfig(
                model=args.model,
                base_url=args.base_url,
                api_style=args.api_style,
                response_format=args.response_format,
                api_key_env=args.api_key_env,
                env_file=args.env_file,
                reasoning_effort=args.reasoning_effort,
                temperature=args.temperature,
                timeout_seconds=args.timeout,
            )
            validated = OpenAICompatibleJudge(cfg).judge_bundle(args.bundle, args.output)
            print(
                f"Judged {validated['dimension']}: status={validated['status']} "
                f"score_raw={validated['score_raw']}/{validated['score_max']} "
                f"score_01={validated['score_01']} issues={validated['issue_count']}"
            )
            return 0

        from subjective_evaluation.open_review import validate_review, verify_artifacts, write_report

        bundle = read(args.bundle)
        verify_artifacts(bundle, args.bundle.parent)
        validated = validate_review(bundle, read(args.review), {"type": args.reviewer_type, "name": args.reviewer})
        write_once(args.output, validated)
        write_report(validated, args.output.with_suffix(".html"))
        print(
            f"Validated {validated['dimension']}: status={validated['status']} "
            f"score_raw={validated['score_raw']}/{validated['score_max']} score_01={validated['score_01']}"
        )
        return 0
    except (EvaluationError, ValueError, FileExistsError, FileNotFoundError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
