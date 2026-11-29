"""Offline tests for subjective MLLM-as-a-judge evaluation, blind isolation, and cleaned D2 O7 rules."""
from __future__ import annotations

from copy import deepcopy
import csv
import json
from pathlib import Path

import pytest

from D2_requirement_satisfaction.evaluator import evaluate as evaluate_d2
from plangrader import JudgeConfig, OpenAICompatibleJudge, evaluate_case, evaluate_submission
from plangrader.adapter import adapt_case_inputs
from plangrader.cli import main as cli_main
from preprocessing.geometry_rules import EvaluationError
from preprocessing.matching import preprocess
from subjective_evaluation import (
    build_review_bundle,
    output_schema,
    validate_record,
    validate_review,
    validate_review_schema,
)
from subjective_evaluation.__main__ import main as sub_cli_main

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_DIR = REPO_ROOT / "examples" / "synthetic_apartment"


def _load_example() -> tuple[dict, dict, dict]:
    return (
        json.loads((EXAMPLE_DIR / "generated.json").read_text(encoding="utf-8")),
        json.loads((EXAMPLE_DIR / "task.json").read_text(encoding="utf-8")),
        json.loads((EXAMPLE_DIR / "gt.json").read_text(encoding="utf-8")),
    )


def test_d2_o7_ignores_legacy_additional_position_tolerance(tmp_path: Path):
    """D2 O7 must use strictly task position_tolerance_m (0.05 m), never spatial_context overrides."""
    gen, task, _ = _load_example()
    # Shift generated entrance 0.09 m perpendicular to required edge (> 0.05 m, < 0.13 m).
    shifted = deepcopy(gen)
    shifted["entrance"]["segment"] = [[1.0, -0.09], [2.0, -0.09]]
    shifted["openings"][0]["segment"] = [[1.0, -0.09], [2.0, -0.09]]

    adapted = adapt_case_inputs(shifted, task_doc=task, input_condition="board2_outline_only", used_task_fields=["outline", "entrance"])
    req = adapted["requirements"]
    gen_int = adapted["generated"]
    spatial_ctx = deepcopy(adapted["spatial_context"])
    spatial_ctx["requirement_metric_policy"] = {
        "O7": {"additional_position_tolerance_m": 0.08, "basis": "legacy_override"}
    }
    matching = preprocess(req, gen_int, None, spatial_context=spatial_ctx)
    res = evaluate_d2(req, gen_int, None, matching, spatial_ctx)
    assert res["metric_scores"]["O7"] == 0.0


def test_subjective_schema_budget_dedup_and_blind_isolation(tmp_path: Path):
    """Verify M=min(10, 2N) scoring, exact deduplication, strict schema validation, and blind isolation."""
    gen, task, gt = _load_example()
    gen["case_id"] = "secret_model_case_999"
    task["task_id"] = "secret_model_case_999"
    gt["case_id"] = "secret_model_case_999"

    calls: list[tuple[str, dict]] = []

    def mock_judge(bundle: dict, bundle_dir: Path) -> dict:
        calls.append((bundle["dimension"], bundle))
        req = bundle["requests"][0]
        # Blind isolation checks: no case_id, no scoring_budget, no objective scores in request.json.
        req_text = (bundle_dir / "request.json").read_text(encoding="utf-8")
        assert "secret_model_case_999" not in req_text
        assert "scoring_budget" not in req
        assert (bundle_dir / "context" / "layout.png").is_file()
        assert (bundle_dir / "prompt.txt").is_file()
        if bundle["dimension"] == "D3":
            # Include one exact duplicate to verify deterministic deduplication (total deduction = 2, M = 8 -> S = 6/8 = 0.75).
            return {
                "status": "complete",
                "issues": [
                    {"location": "U03 (kitchen)", "deduction": 2, "reason": "Narrow layout restricts work clearance."},
                    {"location": "u03 (kitchen)", "deduction": 2, "reason": "Narrow layout restricts work clearance."},
                ],
                "limitations": [],
            }
        return {"status": "complete", "issues": [], "limitations": []}

    out_dir = tmp_path / "full_with_subjective"
    res = evaluate_case(
        gen,
        task=task,
        gt=gt,
        output_dir=out_dir,
        subjective=True,
        judge=mock_judge,
    )
    assert res["status"] == "completed"
    assert res["evaluation_mode"] == "full"
    assert [c[0] for c in calls] == ["D3", "D4", "D5", "D6"]

    # Synthetic apartment has 4 rooms -> M = min(10, 2*4) = 8.
    # D3 objective O1=1.0, O2=1.0; S = (8 - 2) / 8 = 0.75 -> combined = (1 + 1 + 0.75) / 3 = 11/12.
    d3 = res["dimensions"]["D3"]
    assert d3["evaluation_mode"] == "full"
    assert d3["objective_score_0_1"] == pytest.approx(1.0)
    assert d3["subjective_score_0_1"] == pytest.approx(0.75)
    assert d3["score_0_1"] == pytest.approx((1.0 + 1.0 + 0.75) / 3.0)
    assert d3["subjective_review"]["score_raw"] == 6
    assert d3["subjective_review"]["score_max"] == 8
    assert d3["subjective_review"]["issue_count"] == 1
    assert d3["subjective_review"]["total_deduction"] == 2
    assert (out_dir / "D3" / "subjective" / "judged" / "report.html").is_file()

    # D4 with doors has 3 objective metrics + 1 subjective S=1.0 -> (O1+O2+O3+1)/4.
    d4 = res["dimensions"]["D4"]
    o4 = d4["metric_summary"]
    expected_d4 = (o4["O1"]["score_0_1"] + o4["O2"]["score_0_1"] + o4["O3"]["score_0_1"] + 1.0) / 4.0
    assert d4["score_0_1"] == pytest.approx(expected_d4)
    assert res["overall_0_1"] != res["objective_overall_0_1"]

    # Schema validation rejects invalid payloads.
    with pytest.raises(EvaluationError):
        validate_review_schema({"status": "complete", "issues": [{"location": "U01", "deduction": 3, "reason": "bad"}], "limitations": []})
    with pytest.raises(EvaluationError):
        validate_review_schema({"status": "complete", "issues": [], "limitations": [], "extra_field": 1})
    with pytest.raises(EvaluationError):
        validate_review(
            calls[0][1],
            {"status": "not_evaluable", "issues": [], "limitations": []},
            {"type": "human", "name": "tester"},
        )
    # Conflicting deduction on duplicate issue must fail.
    with pytest.raises(EvaluationError):
        validate_review(
            calls[0][1],
            {
                "status": "complete",
                "issues": [
                    {"location": "U01", "deduction": 1, "reason": "Same issue"},
                    {"location": "U01", "deduction": 2, "reason": "Same issue"},
                ],
                "limitations": [],
            },
            {"type": "human", "name": "tester"},
        )


def test_subjective_skips_inapplicable_and_gated_dimensions(tmp_path: Path):
    """Door-free layouts skip MLLM calls on D5/D6; <2 valid rooms skips MLLM call on D3."""
    gen, _, _ = _load_example()

    # 1. Door-free layout: D3 and D4 invoke judge; D4 averages (O1+O2+S)/3; D5/D6 stay not_applicable.
    no_doors = deepcopy(gen)
    no_doors["opening_category"] = "none"
    no_doors["openings"] = []
    no_doors.pop("entrance", None)
    called_dims: list[str] = []

    def judge_ok(bundle: dict, _bundle_dir: Path) -> dict:
        called_dims.append(bundle["dimension"])
        return {"status": "complete", "issues": [], "limitations": []}

    res_none = evaluate_case(no_doors, output_dir=tmp_path / "no_doors", subjective=True, judge=judge_ok)
    assert called_dims == ["D3", "D4"]
    assert res_none["dimensions"]["D5"]["status"] == "not_applicable"
    assert res_none["dimensions"]["D6"]["status"] == "not_applicable"
    o4 = res_none["dimensions"]["D4"]["metric_summary"]
    assert o4["O3"]["status"] == "not_applicable"
    assert res_none["dimensions"]["D4"]["score_0_1"] == pytest.approx(
        (o4["O1"]["score_0_1"] + o4["O2"]["score_0_1"] + 1.0) / 3.0
    )

    # 2. Single-room layout triggers D3 room-count gate -> score 0.0 without calling judge.
    one_room = deepcopy(no_doors)
    one_room["rooms"] = [one_room["rooms"][0]]
    one_room["walls"] = []
    one_room.pop("wall_occupancy", None)
    gate_calls: list[str] = []

    def judge_never(bundle: dict, _bundle_dir: Path) -> dict:
        gate_calls.append(bundle["dimension"])
        return {"status": "complete", "issues": [], "limitations": []}

    res_gate = evaluate_case(
        one_room,
        output_dir=tmp_path / "one_room",
        dimensions=("D3",),
        subjective=True,
        judge=judge_never,
    )
    assert gate_calls == []
    assert res_gate["dimensions"]["D3"]["status"] == "complete"
    assert res_gate["dimensions"]["D3"]["score_0_1"] == 0.0
    assert res_gate["dimensions"]["D3"]["subjective_score_0_1"] is None


@pytest.mark.parametrize("api_style", ["chat_completions", "responses"])
def test_openai_compatible_judge_client_and_key_privacy(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api_style: str):
    """Test both chat_completions and responses wire formats with mocked transport and zero key leakage."""
    gen, _, _ = _load_example()
    secret_key = "test-user-supplied-key-do-not-leak"
    monkeypatch.setenv("CUSTOM_JUDGE_KEY", secret_key)

    captured: list[dict] = []

    def fake_transport(url: str, payload: dict, headers: dict, timeout: float) -> dict:
        captured.append({"url": url, "payload": payload, "headers": headers, "timeout": timeout})
        review_json = json.dumps(
            {
                "status": "complete",
                "issues": [{"location": "U04", "deduction": 1, "reason": "Compact bathroom clearance."}],
                "limitations": [],
            }
        )
        if api_style == "responses":
            return {"id": "resp_test_001", "model": "mock-mllm-v1", "status": "completed", "output_text": review_json}
        return {
            "id": "chatcmpl_test_001",
            "model": "mock-mllm-v1",
            "choices": [{"message": {"role": "assistant", "content": review_json}}],
        }

    cfg = JudgeConfig(
        model="mock-mllm-v1",
        base_url="https://api.example.invalid/v1",
        api_style=api_style,
        api_key_env="CUSTOM_JUDGE_KEY",
        reasoning_effort="medium",
        timeout_seconds=120,
    )
    assert secret_key not in repr(cfg)
    judge = OpenAICompatibleJudge(cfg, transport=fake_transport)

    out_dir = tmp_path / f"client_{api_style}"
    res = evaluate_case(gen, output_dir=out_dir, dimensions=("D3",), subjective=True, judge=judge)
    assert res["status"] == "completed"
    assert len(captured) == 1

    req_info = captured[0]
    expected_suffix = "/responses" if api_style == "responses" else "/chat/completions"
    assert req_info["url"].endswith(expected_suffix)
    assert req_info["headers"]["Authorization"] == f"Bearer {secret_key}"
    assert req_info["timeout"] == 120.0
    if api_style == "responses":
        assert req_info["payload"]["store"] is False
        assert req_info["payload"]["reasoning"] == {"effort": "medium"}
        assert req_info["payload"]["text"]["format"]["schema"] == output_schema()
        user_items = req_info["payload"]["input"][1]["content"]
        assert any(it.get("type") == "input_image" and it["image_url"].startswith("data:image/png;base64,") for it in user_items)
    else:
        assert req_info["payload"]["reasoning_effort"] == "medium"
        assert req_info["payload"]["response_format"]["json_schema"]["schema"] == output_schema()
        user_items = req_info["payload"]["messages"][1]["content"]
        assert any(it.get("type") == "image_url" and it["image_url"]["url"].startswith("data:image/png;base64,") for it in user_items)

    # Confirm the secret API key never appears in any persisted artifact.
    for p in out_dir.rglob("*"):
        if p.is_file() and p.suffix in {".json", ".txt", ".html", ".csv"}:
            assert secret_key not in p.read_text(encoding="utf-8")


def test_subjective_missing_api_key_fails_fast_and_env_file_and_batch_csv(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Missing key fails cleanly before wiping output; .env file and loopback URL work; batch CSV adds subjective columns."""
    gen, task, _ = _load_example()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("PLANGRADER_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    monkeypatch.delenv("PLANGRADER_MODEL", raising=False)

    sentinel_dir = tmp_path / "protected_out"
    sentinel_dir.mkdir()
    (sentinel_dir / "keep.txt").write_text("do not delete", encoding="utf-8")

    # CLI fails fast with exit code 2 without wiping sentinel_dir.
    rc = cli_main(
        [
            "evaluate",
            "--generated",
            str(EXAMPLE_DIR / "generated.json"),
            "--out",
            str(sentinel_dir),
            "--overwrite",
            "--dimensions",
            "D3",
            "--subjective",
            "--judge-model",
            "mock-model",
        ]
    )
    assert rc == 2
    assert (sentinel_dir / "keep.txt").is_file()

    # Loopback endpoint (e.g. local Ollama/vLLM) works without an API key.
    local_resolved = JudgeConfig(model="local-vl", base_url="http://127.0.0.1:11434/v1").resolve()
    assert local_resolved["api_key"] is None
    assert local_resolved["base_url"] == "http://127.0.0.1:11434/v1"

    # Explicit .env file loads credentials cleanly.
    env_file = tmp_path / "judge.env"
    env_file.write_text('OPENAI_API_KEY="env-file-key"\nPLANGRADER_MODEL=demo-judge\n', encoding="utf-8")
    env_resolved = JudgeConfig(env_file=env_file).resolve()
    assert env_resolved["api_key"] == "env-file-key"
    assert env_resolved["model"] == "demo-judge"

    # Batch submission with subjective=True writes combined and subjective columns to scores.csv.
    plans_dir = tmp_path / "plans"
    plans_dir.mkdir()
    (plans_dir / "case_a.json").write_text(json.dumps({**gen, "case_id": "case_a"}), encoding="utf-8")
    tasks_dir = tmp_path / "tasks"
    tasks_dir.mkdir()
    (tasks_dir / "case_a.json").write_text(json.dumps({**task, "task_id": "case_a"}), encoding="utf-8")

    batch_out = tmp_path / "batch_sub"
    batch_res = evaluate_submission(
        plans_dir,
        tasks_path=tasks_dir,
        output_dir=batch_out,
        dimensions=("D2", "D3"),
        subjective=True,
        judge=lambda bundle, _d: {
            "status": "complete",
            "issues": [{"location": "U01", "deduction": 2, "reason": "Awkward circulation corner."}],
            "limitations": [],
        },
    )
    assert batch_res["status"] == "completed"
    assert batch_res["evaluation_mode"] == "full"
    assert batch_res["mean_overall_0_5"] < batch_res["mean_objective_overall_0_5"]

    with (batch_out / "scores.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1
    assert "D3_objective_0_1" in rows[0]
    assert "D3_subjective_0_1" in rows[0]
    assert "overall_0_5" in rows[0]
    assert float(rows[0]["D3_subjective_0_1"]) == pytest.approx(0.75)

    # Standalone subjective_evaluation CLI: prepare + validate.
    prep_out = tmp_path / "cli_sub_prep"
    assert sub_cli_main(
        [
            "prepare",
            "--dimension",
            "D3",
            "--units",
            str(batch_out / "cases" / "case_a" / "D3" / "units.json"),
            "--objective",
            str(batch_out / "cases" / "case_a" / "D3" / "objective" / "objective.json"),
            "--output",
            str(prep_out),
        ]
    ) == 0
    raw_review = tmp_path / "manual_review.json"
    raw_review.write_text(json.dumps({"status": "complete", "issues": [], "limitations": []}), encoding="utf-8")
    val_out = tmp_path / "cli_validated.json"
    assert sub_cli_main(
        [
            "validate",
            "--bundle",
            str(prep_out / "bundle.json"),
            "--review",
            str(raw_review),
            "--reviewer",
            "architect_a",
            "--reviewer-type",
            "human",
            "--output",
            str(val_out),
        ]
    ) == 0
    rec = json.loads(val_out.read_text(encoding="utf-8"))
    assert validate_record(rec) == {"S": 1.0}
    assert val_out.with_suffix(".html").is_file()


def test_audit_regressions_blind_ids_applicability_and_provider_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Regression tests covering all 9 release-audit findings."""
    import io
    import urllib.error
    import urllib.request

    from plangrader.cli import _print_single_summary
    from subjective_evaluation.anonymization import assert_blind
    from subjective_evaluation.client import DEFAULT_USER_AGENT, _extract_json_object, _http_post_json, load_dotenv_file

    gen, _, _ = _load_example()

    # 1. Common English case_ids ('plan', 'layout', 'living', 'U01') must not false-positive assert_blind.
    for common_id in ("plan", "layout", "living", "U01"):
        doc = deepcopy(gen)
        doc["case_id"] = common_id
        res = evaluate_case(
            doc,
            output_dir=tmp_path / f"common_{common_id}",
            dimensions=("D3",),
            subjective=True,
            judge=lambda _b, _d: {"status": "complete", "issues": [], "limitations": []},
        )
        assert res["status"] == "completed"
        assert res["dimensions"]["D3"]["status"] == "complete"

    # Real leakage into a dynamic field is still rejected by assert_blind.
    with pytest.raises(EvaluationError):
        assert_blind({"brief": {"rooms": [{"note": "leaked_secret_case_999"}]}}, ["leaked_secret_case_999"])

    # 2. All-not_applicable D4 ([StudyRoom, Bathroom]) and partial-applicable D6 ([Bathroom, Bathroom]) skip judge cleanly.
    two_room = deepcopy(gen)
    two_room["rooms"] = [
        {"id": "R01", "type": "StudyRoom", "geometry": {"type": "Polygon", "coordinates": [[[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0], [0.0, 0.0]]]}},
        {"id": "R02", "type": "Bathroom", "geometry": {"type": "Polygon", "coordinates": [[[4.0, 0.0], [7.0, 0.0], [7.0, 4.0], [4.0, 4.0], [4.0, 0.0]]]}},
    ]
    two_room["outline"] = {"type": "Polygon", "coordinates": [[[0.0, 0.0], [7.0, 0.0], [7.0, 4.0], [0.0, 4.0], [0.0, 0.0]]]}
    two_room["walls"] = [{"id": "W01", "room_ids": ["R01", "R02"], "start": [4.0, 0.0], "end": [4.0, 4.0], "thickness_m": 0.0}]
    two_room.pop("wall_occupancy", None)
    two_room["openings"] = [
        {"id": "O1", "kind": "door", "role": "entry", "room_ids": ["R01"], "segment": [[1.0, 0.0], [2.0, 0.0]], "width_m": 1.0},
        {"id": "O2", "kind": "door", "role": "interior", "room_ids": ["R01", "R02"], "segment": [[4.0, 1.0], [4.0, 2.0]], "width_m": 1.0},
        {"id": "O3", "kind": "window", "role": "exterior", "room_ids": ["R01"], "segment": [[0.0, 1.0], [0.0, 2.5]], "width_m": 1.5},
        {"id": "O4", "kind": "window", "role": "exterior", "room_ids": ["R02"], "segment": [[7.0, 1.0], [7.0, 2.0]], "width_m": 1.0},
    ]
    two_room["entrance"] = {"opening_id": "O1", "segment": [[1.0, 0.0], [2.0, 0.0]]}

    na_calls: list[str] = []

    def track_judge(bundle: dict, _d: Path) -> dict:
        na_calls.append(bundle["dimension"])
        return {"status": "complete", "issues": [], "limitations": []}

    res_na = evaluate_case(
        two_room,
        output_dir=tmp_path / "d4_na",
        dimensions=("D3", "D4"),
        subjective=True,
        judge=track_judge,
    )
    assert res_na["status"] == "completed"
    assert res_na["dimensions"]["D4"]["status"] == "not_applicable"
    assert na_calls == ["D3"]
    _print_single_summary(res_na)  # Must never raise TypeError.

    # Partial D6 ([Bathroom, Bathroom]: O1 daylight not_applicable) skips judge and matches objective-only mode.
    two_baths = deepcopy(two_room)
    two_baths["rooms"][0]["type"] = "Bathroom"
    d6_calls: list[str] = []
    res_d6_sub = evaluate_case(
        two_baths,
        output_dir=tmp_path / "d6_partial_sub",
        dimensions=("D6",),
        subjective=True,
        judge=lambda b, _d: (d6_calls.append(b["dimension"]) or {"status": "complete", "issues": [], "limitations": []}),
    )
    res_d6_obj = evaluate_case(two_baths, output_dir=tmp_path / "d6_partial_obj", dimensions=("D6",))
    assert d6_calls == []
    assert res_d6_sub["dimensions"]["D6"]["status"] == "not_applicable"
    assert res_d6_obj["dimensions"]["D6"]["status"] == "not_applicable"

    # 3. Default User-Agent + response_format ('json_object' and 'none').
    for rfmt in ("json_object", "none"):
        seen_req: list[tuple[dict, dict]] = []

        def fake_tp(_url: str, payload: dict, headers: dict, _timeout: float) -> dict:
            seen_req.append((payload, headers))
            return {
                "id": "cmpl_rfmt",
                "model": "compat-vlm",
                "choices": [{"message": {"role": "assistant", "content": '{"status":"complete","issues":[],"limitations":[]}'}}],
            }

        cfg = JudgeConfig(
            model="compat-vlm",
            api_key="test-key-rfmt",
            base_url="https://api.example.invalid/v1",
            response_format=rfmt,
        )
        res_rf = evaluate_case(
            gen,
            output_dir=tmp_path / f"rfmt_{rfmt}",
            dimensions=("D3",),
            subjective=True,
            judge=OpenAICompatibleJudge(cfg, transport=fake_tp),
        )
        assert res_rf["status"] == "completed"
        payload, headers = seen_req[0]
        assert headers["User-Agent"] == DEFAULT_USER_AGENT
        if rfmt == "json_object":
            assert payload["response_format"] == {"type": "json_object"}
        else:
            assert "response_format" not in payload

    # 4. Raw API key echoed without 'Bearer ' in HTTP 401 is scrubbed before error leaves client.
    raw_secret = "custom-echoed-key-9876543210"

    def raise_401(_req, timeout=None):
        err_body = io.BytesIO(f'{{"error":"Incorrect API key provided: {raw_secret}"}}'.encode("utf-8"))
        raise urllib.error.HTTPError("https://api.example.invalid/v1/chat/completions", 401, "Unauthorized", {}, err_body)

    monkeypatch.setattr(urllib.request, "urlopen", raise_401)
    with pytest.raises(EvaluationError) as exc_info:
        _http_post_json(
            "https://api.example.invalid/v1/chat/completions",
            {"model": "x"},
            {"Authorization": f"Bearer {raw_secret}"},
            10.0,
        )
    assert raw_secret not in str(exc_info.value)
    assert "[redacted]" in str(exc_info.value)

    # 5. _extract_json_object handles <think>...</think> and prose containing braces.
    thinking_reply = (
        '<think>Checking room U01 {width: 3.0} and {"draft": true} before scoring.</think>\n'
        'Here is my review {"note": "preamble"}:\n'
        '{"status": "complete", "issues": [{"location": "U02", "deduction": 1, "reason": "Tight doorway."}], "limitations": []}'
    )
    parsed = _extract_json_object(thinking_reply)
    assert parsed["status"] == "complete"
    assert len(parsed["issues"]) == 1

    # 6. load_dotenv_file strips unquoted inline comments while preserving '#' inside quotes.
    dotenv = tmp_path / "inline.env"
    dotenv.write_text(
        'OPENAI_API_KEY=plain-key-123 # trailing comment\n'
        'QUOTED_VAL="keep#hash" # comment after quote\n',
        encoding="utf-8",
    )
    loaded = load_dotenv_file(dotenv)
    assert loaded["OPENAI_API_KEY"] == "plain-key-123"
    assert loaded["QUOTED_VAL"] == "keep#hash"

    # 7. Standalone subjective CLI returns clean exit code 2 on missing bundle; bad policy fails before --overwrite wipes dir.
    assert sub_cli_main(["judge", "--bundle", str(tmp_path / "missing.json"), "--output", str(tmp_path / "x")]) == 2
    keep_dir = tmp_path / "keep_policy"
    keep_dir.mkdir()
    (keep_dir / "sentinel.txt").write_text("safe", encoding="utf-8")
    with pytest.raises(EvaluationError):
        evaluate_case(
            gen,
            output_dir=keep_dir,
            dimensions=("D3",),
            overwrite=True,
            subjective=True,
            judge=lambda _b, _d: {"status": "complete", "issues": [], "limitations": []},
            subjective_policy={"version": "bad_policy"},
        )
    assert (keep_dir / "sentinel.txt").is_file()
