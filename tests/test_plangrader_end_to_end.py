"""End-to-end and security/contract regression tests for HouseBench PlanGrader (D1-D6)."""
from __future__ import annotations

from copy import deepcopy
import csv
import json
from pathlib import Path
import sys
import zipfile

import pytest
from shapely.geometry import Polygon, box, mapping
from shapely.ops import unary_union

from plangrader import evaluate_case, evaluate_submission
from plangrader.cli import main as cli_main
import plangrader.runner as runner_mod
from preprocessing.geometry_rules import EvaluationError

REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLE_DIR = REPO_ROOT / "examples" / "synthetic_apartment"


def _load_example():
    gen = json.loads((EXAMPLE_DIR / "generated.json").read_text(encoding="utf-8"))
    task = json.loads((EXAMPLE_DIR / "task.json").read_text(encoding="utf-8"))
    gt = json.loads((EXAMPLE_DIR / "gt.json").read_text(encoding="utf-8"))
    return gen, task, gt


def _make_thick_layout():
    """Return a valid net_room_interior layout with 0.16 m wall_occupancy."""
    t = 0.08
    outline = box(0.0, 0.0, 8.0, 6.0)
    r1 = box(t, t, 5.0 - t, 3.5 - t)
    r2 = box(5.0 + t, t, 8.0 - t, 3.5 - t)
    r3 = box(t, 3.5 + t, 4.0 - t, 6.0 - t)
    r4 = box(4.0 + t, 3.5 + t, 8.0 - t, 6.0 - t)
    wall_occ = outline.difference(unary_union([r1, r2, r3, r4]))
    return {
        "case_id": "thick_001",
        "coordinates": {"unit": "m", "x": "right", "y": "down", "area_basis": "net_room_interior"},
        "opening_category": "doors_windows",
        "outline": mapping(outline),
        "wall_occupancy": mapping(wall_occ),
        "entrance": {"opening_id": "O_entry", "segment": [[1.0, 0.0], [2.0, 0.0]]},
        "rooms": [
            {"id": "R01", "type": "LivingRoom", "geometry": mapping(r1)},
            {"id": "R02", "type": "Bedroom", "geometry": mapping(r2)},
            {"id": "R03", "type": "Kitchen", "geometry": mapping(r3)},
            {"id": "R04", "type": "Bathroom", "geometry": mapping(r4)},
        ],
        "walls": [
            {"id": "W1", "room_ids": ["R01", "R02"], "start": [5.0, 0.0], "end": [5.0, 3.5], "thickness_m": 0.16},
            {"id": "W2", "room_ids": ["R01", "R03"], "start": [0.0, 3.5], "end": [4.0, 3.5], "thickness_m": 0.16},
            {"id": "W3", "room_ids": ["R01", "R04"], "start": [4.0, 3.5], "end": [5.0, 3.5], "thickness_m": 0.16},
            {"id": "W4", "room_ids": ["R02", "R04"], "start": [5.0, 3.5], "end": [8.0, 3.5], "thickness_m": 0.16},
            {"id": "W5", "room_ids": ["R03", "R04"], "start": [4.0, 3.5], "end": [4.0, 6.0], "thickness_m": 0.16},
        ],
        "openings": [
            {"id": "O_entry", "kind": "door", "role": "entry", "room_ids": ["R01"], "segment": [[1.0, t / 2], [2.0, t / 2]], "width_m": 1.0},
            {"id": "O_d1", "kind": "door", "role": "interior", "room_ids": ["R01", "R02"], "segment": [[5.0, 1.2], [5.0, 2.2]], "width_m": 1.0},
            {"id": "O_d2", "kind": "door", "role": "interior", "room_ids": ["R01", "R03"], "segment": [[1.5, 3.5], [2.5, 3.5]], "width_m": 1.0},
            {"id": "O_d3", "kind": "door", "role": "interior", "room_ids": ["R01", "R04"], "segment": [[4.1, 3.5], [4.9, 3.5]], "width_m": 0.8},
            {"id": "O_w1", "kind": "window", "role": "exterior", "room_ids": ["R01"], "segment": [[t / 2, 0.5], [t / 2, 3.0]], "width_m": 2.5},
            {"id": "O_w2", "kind": "window", "role": "exterior", "room_ids": ["R02"], "segment": [[8.0 - t / 2, 0.7], [8.0 - t / 2, 2.7]], "width_m": 2.0},
            {"id": "O_w3", "kind": "window", "role": "exterior", "room_ids": ["R03"], "segment": [[1.0, 6.0 - t / 2], [2.5, 6.0 - t / 2]], "width_m": 1.5},
            {"id": "O_w4", "kind": "window", "role": "exterior", "room_ids": ["R04"], "segment": [[5.5, 6.0 - t / 2], [6.5, 6.0 - t / 2]], "width_m": 1.0},
        ],
    }


def test_synthetic_full_d1_to_d6(tmp_path: Path):
    gen, task, gt = _load_example()
    res = evaluate_case(gen, task=task, gt=gt, output_dir=tmp_path / "full")

    assert res["status"] == "completed"
    assert res["failed_dimensions"] == []
    assert res["has_task"] is True
    assert res["has_gt"] is True
    for dim in ("D1", "D2", "D3", "D4", "D5", "D6"):
        dr = res["dimensions"][dim]
        assert dr["status"] == "complete", f"{dim} failed: {dr}"
        assert 0.0 <= dr["score_0_1"] <= 1.0
        assert 0.0 <= dr["score_0_5"] <= 5.0

    assert res["dimensions"]["D2"]["score_0_1"] > 0.99
    assert res["dimensions"]["D3"]["score_0_1"] == 1.0
    assert res["dimensions"]["D5"]["score_0_1"] == 1.0
    assert res["dimensions"]["D6"]["score_0_1"] == 1.0
    assert 0.5 < res["dimensions"]["D1"]["score_0_1"] < 1.0

    same_res = evaluate_case(gen, gt=gen, output_dir=tmp_path / "same_gt", dimensions=("D1",))
    assert same_res["dimensions"]["D1"]["status"] == "complete"
    assert same_res["dimensions"]["D1"]["score_0_1"] > 0.999


def test_task_free_gt_free_custom_style(tmp_path: Path):
    gen, _, _ = _load_example()
    custom = deepcopy(gen)
    custom["case_id"] = "custom_0042"
    custom["rooms"][1]["type"] = "MasterRoom"

    res = evaluate_case(custom, output_dir=tmp_path / "custom_standalone")
    assert res["status"] == "completed"
    assert res["case_id"] == "custom_0042"
    assert res["dimensions"]["D1"]["status"] == "not_applicable"
    assert res["dimensions"]["D2"]["status"] == "not_applicable"
    for dim in ("D3", "D4", "D5", "D6"):
        assert res["dimensions"][dim]["status"] == "complete", f"{dim} failed: {res['dimensions'][dim]}"
    assert res["overall_dimensions_included"] == ["D3", "D4", "D5", "D6"]


def test_opening_capability_tracks(tmp_path: Path):
    gen, _, _ = _load_example()

    none_doc = deepcopy(gen)
    none_doc["opening_category"] = "none"
    none_doc["openings"] = []
    none_doc.pop("entrance", None)
    r_none = evaluate_case(none_doc, output_dir=tmp_path / "cap_none")
    assert r_none["status"] == "completed"
    assert r_none["dimensions"]["D3"]["status"] == "complete"
    assert r_none["dimensions"]["D4"]["status"] == "complete"
    assert r_none["dimensions"]["D5"]["status"] == "not_applicable"
    assert r_none["dimensions"]["D6"]["status"] == "not_applicable"

    doors_doc = deepcopy(gen)
    doors_doc["opening_category"] = "doors"
    doors_doc["openings"] = [o for o in doors_doc["openings"] if o["kind"] != "window"]
    r_doors = evaluate_case(doors_doc, output_dir=tmp_path / "cap_doors")
    assert r_doors["status"] == "completed"
    assert r_doors["dimensions"]["D3"]["status"] == "complete"
    assert r_doors["dimensions"]["D4"]["status"] == "complete"
    assert r_doors["dimensions"]["D5"]["status"] == "complete"
    assert r_doors["dimensions"]["D6"]["status"] == "not_applicable"


def test_thick_wall_net_interior_with_apertures(tmp_path: Path):
    thick_gen = _make_thick_layout()
    _, task, _ = _load_example()
    thick_task = deepcopy(task)
    thick_task["task_id"] = "thick_001"

    res = evaluate_case(thick_gen, task=thick_task, output_dir=tmp_path / "thick")
    assert res["status"] == "completed"
    for dim in ("D2", "D3", "D4", "D5", "D6"):
        assert res["dimensions"][dim]["status"] == "complete", f"{dim} failed: {res['dimensions'][dim]}"
    assert res["dimensions"]["D2"]["score_0_1"] > 0.95
    assert res["dimensions"]["D5"]["score_0_1"] == 1.0
    assert res["dimensions"]["D6"]["score_0_1"] == 1.0


def test_unrecognized_room_type_penalized_cleanly(tmp_path: Path):
    gen, task, gt = _load_example()
    mod = deepcopy(gen)
    extra_poly = Polygon([(8.0, 0.0), (10.0, 0.0), (10.0, 3.5), (8.0, 3.5), (8.0, 0.0)])
    mod["rooms"].append({"id": "R05", "type": "UnknownSpace", "geometry": mapping(extra_poly)})
    mod["outline"] = mapping(box(0.0, 0.0, 10.0, 6.0))
    for o in mod["openings"]:
        if o["id"] == "O_w2":
            o["segment"] = [[5.5, 0.0], [7.5, 0.0]]

    res = evaluate_case(mod, task=task, gt=gt, output_dir=tmp_path / "unknown_room")
    assert res["status"] == "completed"
    for dim in ("D1", "D2", "D3", "D4", "D5", "D6"):
        assert res["dimensions"][dim]["status"] == "complete", f"{dim} failed: {res['dimensions'][dim]}"
    assert res["dimensions"]["D2"]["metric_summary"]["O1"]["score_0_1"] < 1.0
    assert res["dimensions"]["D3"]["metric_summary"]["O2"]["score_0_1"] < 1.0


def test_submission_zip_batch_cli_and_no_local_paths(tmp_path: Path):
    gen, task, _ = _load_example()

    sub_zip = tmp_path / "submission.zip"
    manifest = {
        "model": "test_generator",
        "input_condition": "board3_outline_and_rooms",
        "opening_category": "doors_windows",
        "cases": [
            {
                "case_id": "synthetic_001",
                "status": "completed",
                "has_design": True,
                "generated": "cases/synthetic_001/generated.json",
                "run_log": "cases/synthetic_001/run_log.json",
            },
            {
                "case_id": "synthetic_002",
                "status": "failed",
                "has_design": False,
                "run_log": "cases/synthetic_002/run_log.json",
            },
        ],
    }
    run_log_ok = {
        "case_id": "synthetic_001",
        "model": "test_generator",
        "input_condition": "board3_outline_and_rooms",
        "used_task_fields": ["outline", "entrance", "rooms", "room_counts", "relations", "relative_positions"],
        "status": "completed",
    }
    run_log_fail = {"case_id": "synthetic_002", "status": "failed", "failure_reason": "timeout"}

    with zipfile.ZipFile(sub_zip, "w") as zf:
        zf.writestr("manifest.json", json.dumps(manifest))
        zf.writestr("cases/synthetic_001/generated.json", json.dumps(gen))
        zf.writestr("cases/synthetic_001/run_log.json", json.dumps(run_log_ok))
        zf.writestr("cases/synthetic_002/run_log.json", json.dumps(run_log_fail))

    tasks_zip = tmp_path / "tasks.zip"
    with zipfile.ZipFile(tasks_zip, "w") as zf:
        zf.writestr("tasks/synthetic_001/task.json", json.dumps(task))

    out_dir = tmp_path / "batch_out"
    rc = cli_main(
        [
            "evaluate",
            "--submission",
            str(sub_zip),
            "--tasks",
            str(tasks_zip),
            "--out",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary_text = (out_dir / "summary.json").read_text(encoding="utf-8")
    summary = json.loads(summary_text)
    assert summary["status"] == "completed"
    assert summary["total_cases"] == 2
    assert summary["completed_cases"] == 1
    assert summary["partial_cases"] == 0
    assert summary["failed_cases"] == 0
    assert summary["missing_generated_cases"] == 1
    assert summary["dimension_summary"]["D1"]["completed_count"] == 0
    for dim in ("D2", "D3", "D4", "D5", "D6"):
        assert summary["dimension_summary"][dim]["completed_count"] == 1

    # Sanitized submission metadata & D6 runtime must not leak local paths or executable paths.
    sub_meta = summary["submission"]
    assert "source" not in sub_meta
    assert sub_meta["source_name"] == "submission.zip"
    assert sub_meta["source_kind"] == "zip"
    assert len(sub_meta["source_sha256"]) == 64
    assert str(tmp_path) not in summary_text

    d6_obj_text = (out_dir / "cases" / "synthetic_001" / "D6" / "objective" / "d6_objective.json").read_text(encoding="utf-8")
    d6_obj = json.loads(d6_obj_text)
    assert "executable" not in d6_obj["runtime"]
    assert sys.executable not in d6_obj_text

    with (out_dir / "scores.csv").open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert rows[0]["case_id"] == "synthetic_001"
    assert rows[0]["status"] == "completed"
    assert rows[1]["case_id"] == "synthetic_002"
    assert rows[1]["status"] == "missing_generated"


def test_nonempty_output_dir_guard_and_partial_failure_handling(tmp_path: Path, monkeypatch):
    gen, task, gt = _load_example()
    out_dir = tmp_path / "reuse_out"

    rc1 = cli_main(
        [
            "evaluate",
            "--generated",
            str(EXAMPLE_DIR / "generated.json"),
            "--task",
            str(EXAMPLE_DIR / "task.json"),
            "--gt",
            str(EXAMPLE_DIR / "gt.json"),
            "--out",
            str(out_dir),
        ]
    )
    assert rc1 == 0

    # Re-running into a non-empty directory without --overwrite must fail cleanly.
    with pytest.raises(FileExistsError):
        evaluate_case(gen, task=task, gt=gt, output_dir=out_dir)
    rc2 = cli_main(
        [
            "evaluate",
            "--generated",
            str(EXAMPLE_DIR / "generated.json"),
            "--task",
            str(EXAMPLE_DIR / "task.json"),
            "--gt",
            str(EXAMPLE_DIR / "gt.json"),
            "--out",
            str(out_dir),
        ]
    )
    assert rc2 == 2

    # Re-running with --overwrite succeeds and produces complete results.
    rc3 = cli_main(
        [
            "evaluate",
            "--generated",
            str(EXAMPLE_DIR / "generated.json"),
            "--task",
            str(EXAMPLE_DIR / "task.json"),
            "--gt",
            str(EXAMPLE_DIR / "gt.json"),
            "--out",
            str(out_dir),
            "--overwrite",
        ]
    )
    assert rc3 == 0

    # If any applicable dimension fails, status must be 'partial', overall must be None, and CLI exits 2.
    import D3_room_rationality.evaluator as d3_eval

    def _boom(*args, **kwargs):
        raise RuntimeError("simulated D3 failure")

    monkeypatch.setattr(d3_eval, "objective", _boom)
    partial_dir = tmp_path / "partial_out"
    rc4 = cli_main(
        [
            "evaluate",
            "--generated",
            str(EXAMPLE_DIR / "generated.json"),
            "--task",
            str(EXAMPLE_DIR / "task.json"),
            "--out",
            str(partial_dir),
        ]
    )
    assert rc4 == 2
    partial = json.loads((partial_dir / "case_summary.json").read_text(encoding="utf-8"))
    assert partial["status"] == "partial"
    assert partial["failed_dimensions"] == ["D3"]
    assert partial["objective_overall_0_1"] is None
    assert partial["objective_overall_0_5"] is None
    assert partial["overall_dimensions_included"] == []
    assert partial["dimensions"]["D2"]["status"] == "complete"
    assert partial["dimensions"]["D3"]["status"] == "evaluation_error"


def test_batch_rejects_path_traversal_duplicate_ids_and_zip_limits(tmp_path: Path, monkeypatch):
    gen, _, _ = _load_example()

    # 1. Directory manifest path traversal in 'generated'.
    trav_dir = tmp_path / "trav_dir"
    trav_dir.mkdir()
    (tmp_path / "outside.json").write_text(json.dumps(gen), encoding="utf-8")
    (trav_dir / "manifest.json").write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "case_id": "synthetic_001",
                        "has_design": True,
                        "generated": "../outside.json",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Path traversal"):
        evaluate_submission(trav_dir, output_dir=tmp_path / "out_trav")

    # 2. Unsafe case_id attempting output directory escape.
    bad_cid_dir = tmp_path / "bad_cid"
    bad_cid_dir.mkdir()
    (bad_cid_dir / "manifest.json").write_text(
        json.dumps({"cases": [{"case_id": "../escape", "has_design": False}]}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Unsafe characters"):
        evaluate_submission(bad_cid_dir, output_dir=tmp_path / "out_bad_cid")

    # 3. Duplicate case_id (including case-insensitive filesystem collision).
    dup_dir = tmp_path / "dup_dir"
    (dup_dir / "cases" / "case_a").mkdir(parents=True)
    g1 = {**deepcopy(gen), "case_id": "case_a"}
    (dup_dir / "cases" / "case_a" / "generated.json").write_text(json.dumps(g1), encoding="utf-8")
    (dup_dir / "manifest.json").write_text(
        json.dumps(
            {
                "cases": [
                    {"case_id": "case_a", "has_design": True, "generated": "cases/case_a/generated.json"},
                    {"case_id": "Case_A", "has_design": False},
                ]
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Duplicate case_id"):
        evaluate_submission(dup_dir, output_dir=tmp_path / "out_dup")

    # 4. Raw directory with two JSON files sharing the same case_id.
    raw_dup = tmp_path / "raw_dup"
    raw_dup.mkdir()
    (raw_dup / "a.json").write_text(json.dumps(gen), encoding="utf-8")
    (raw_dup / "b.json").write_text(json.dumps(gen), encoding="utf-8")
    with pytest.raises(ValueError, match="Duplicate case_id"):
        evaluate_submission(raw_dup, output_dir=tmp_path / "out_raw_dup")

    # 5. ZIP member path traversal rejected.
    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.json", json.dumps(gen))
    with pytest.raises(ValueError, match="Path traversal"):
        evaluate_submission(evil_zip, output_dir=tmp_path / "out_evil_zip")

    # 6. ZIP decompression byte limit enforced.
    big_zip = tmp_path / "big.zip"
    with zipfile.ZipFile(big_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("synthetic_001.json", json.dumps(gen))
    monkeypatch.setattr(runner_mod, "MAX_ZIP_MEMBER_BYTES", 256)
    with pytest.raises(ValueError, match="exceeds limit"):
        evaluate_submission(big_zip, output_dir=tmp_path / "out_big_zip")


def test_d2_o5_preserves_typed_adjacency_edges(tmp_path: Path):
    gen, task, _ = _load_example()
    # In the synthetic example, R02 (Bedroom) and R04 (Bathroom) share a wall without a door.
    typed_task = {
        "task_id": "synthetic_001",
        "rooms": deepcopy(task["rooms"]),
        "relations": {
            "adjacency_edges": [
                {"room_ids": ["R02", "R04"], "door_connection": True},
            ]
        },
    }
    explicit_task = {
        "task_id": "synthetic_001",
        "coordinate_system": deepcopy(task["coordinate_system"]),
        "rooms": deepcopy(task["rooms"]),
        "adjacency_conditions": [
            {"rooms": ["R02", "R04"], "mode": "door"},
        ],
    }

    res_typed = evaluate_case(
        gen,
        task=typed_task,
        output_dir=tmp_path / "o5_typed",
        dimensions=("D2",),
        used_task_fields=["relations"],
    )
    res_explicit = evaluate_case(
        gen,
        task=explicit_task,
        output_dir=tmp_path / "o5_explicit",
        dimensions=("D2",),
    )
    assert res_typed["dimensions"]["D2"]["status"] == "complete"
    assert res_explicit["dimensions"]["D2"]["status"] == "complete"
    assert res_typed["dimensions"]["D2"]["metric_summary"]["O5"]["score_0_1"] == 0.0
    assert res_explicit["dimensions"]["D2"]["metric_summary"]["O5"]["score_0_1"] == 0.0

    # Under spatial_adjacent only, the same pair passes because R02 and R04 share a boundary.
    res_spatial = evaluate_case(
        gen,
        task=typed_task,
        output_dir=tmp_path / "o5_spatial",
        dimensions=("D2",),
        used_task_fields=["spatial_adjacent"],
    )
    assert res_spatial["dimensions"]["D2"]["metric_summary"]["O5"]["score_0_1"] == 1.0


def test_board_defaults_and_empty_used_task_fields(tmp_path: Path):
    gen, task, _ = _load_example()

    # Board 1 requires explicit non-empty used_task_fields and forbids outline/entrance.
    with pytest.raises(EvaluationError, match="requires a non-empty 'used_task_fields'"):
        evaluate_case(gen, task=task, output_dir=tmp_path / "b1_missing", dimensions=("D2",), input_condition="board1_graph_only")
    with pytest.raises(EvaluationError, match="requires a non-empty 'used_task_fields'"):
        evaluate_case(
            gen, task=task, output_dir=tmp_path / "b1_empty", dimensions=("D2",), input_condition="board1_graph_only", used_task_fields=[]
        )
    with pytest.raises(EvaluationError, match="does not permit exterior outline/entrance"):
        evaluate_case(
            gen,
            task=task,
            output_dir=tmp_path / "b1_outline",
            dimensions=("D2",),
            input_condition="board1_graph_only",
            used_task_fields=["outline", "room_counts"],
        )
    evaluate_case(
        gen,
        task=task,
        output_dir=tmp_path / "b1_ok",
        dimensions=("D2",),
        input_condition="board1_graph_only",
        used_task_fields=["room_counts", "spatial_adjacent", "relative_positions"],
    )
    b1_raw = json.loads((tmp_path / "b1_ok" / "D2" / "raw_result.json").read_text(encoding="utf-8"))
    assert set(b1_raw["metric_scores"].keys()) == {"O1", "O4", "O5"}

    # Board 2 strictly evaluates outline + entrance only (O6, O7) and rejects room/relation fields or [].
    evaluate_case(
        gen,
        task=task,
        output_dir=tmp_path / "b2_default",
        dimensions=("D2",),
        input_condition="board2_outline_only",
    )
    b2_raw = json.loads((tmp_path / "b2_default" / "D2" / "raw_result.json").read_text(encoding="utf-8"))
    assert set(b2_raw["metric_scores"].keys()) == {"O6", "O7"}
    with pytest.raises(EvaluationError, match="evaluates outline and entrance only"):
        evaluate_case(
            gen,
            task=task,
            output_dir=tmp_path / "b2_rooms",
            dimensions=("D2",),
            input_condition="board2_outline_only",
            used_task_fields=["outline", "entrance", "room_counts"],
        )
    with pytest.raises(EvaluationError, match="cannot use an empty used_task_fields"):
        evaluate_case(
            gen,
            task=task,
            output_dir=tmp_path / "b2_empty",
            dimensions=("D2",),
            input_condition="board2_outline_only",
            used_task_fields=[],
        )

    # Board 3 requires explicit non-empty used_task_fields with outline + at least one room/relation field.
    with pytest.raises(EvaluationError, match="requires a non-empty 'used_task_fields'"):
        evaluate_case(gen, task=task, output_dir=tmp_path / "b3_missing", dimensions=("D2",), input_condition="board3_outline_and_rooms")
    with pytest.raises(EvaluationError, match="requires 'outline'"):
        evaluate_case(
            gen,
            task=task,
            output_dir=tmp_path / "b3_no_outline",
            dimensions=("D2",),
            input_condition="board3_outline_and_rooms",
            used_task_fields=["room_counts", "relations"],
        )
    with pytest.raises(EvaluationError, match="at least one room or relation field"):
        evaluate_case(
            gen,
            task=task,
            output_dir=tmp_path / "b3_outline_only",
            dimensions=("D2",),
            input_condition="board3_outline_and_rooms",
            used_task_fields=["outline", "entrance"],
        )

    # Standalone (no board) explicit empty used_task_fields=[] disables D2 cleanly.
    r_empty = evaluate_case(
        gen,
        task=task,
        output_dir=tmp_path / "empty_fields",
        dimensions=("D2", "D3", "D4"),
        used_task_fields=[],
    )
    assert r_empty["status"] == "completed"
    assert r_empty["has_task"] is False
    assert r_empty["dimensions"]["D2"]["status"] == "not_applicable"
    assert r_empty["dimensions"]["D2"]["reason"] == "no_task_fields_used"
    assert r_empty["dimensions"]["D3"]["status"] == "complete"
    assert r_empty["dimensions"]["D4"]["status"] == "complete"


def test_mismatched_gt_or_task_identifiers_rejected(tmp_path: Path):
    gen, task, gt = _load_example()

    bad_gt_id = deepcopy(gt)
    bad_gt_id["case_id"] = "different_case_id"
    with pytest.raises(EvaluationError, match="conflicts with"):
        evaluate_case(gen, gt=bad_gt_id, output_dir=tmp_path / "bad_gt_id", dimensions=("D1",))

    bad_gt_frame = deepcopy(gt)
    bad_gt_frame["coordinates"] = {**bad_gt_frame["coordinates"], "frame_id": "frame_b"}
    gen_frame = deepcopy(gen)
    gen_frame["coordinates"] = {**gen_frame["coordinates"], "frame_id": "frame_a"}
    with pytest.raises(EvaluationError, match="conflicts with"):
        evaluate_case(gen_frame, gt=bad_gt_frame, output_dir=tmp_path / "bad_gt_frame", dimensions=("D1",))

    bad_task_id = deepcopy(task)
    bad_task_id["task_id"] = "different_task_id"
    with pytest.raises(EvaluationError, match="conflicts with"):
        evaluate_case(gen, task=bad_task_id, output_dir=tmp_path / "bad_task_id", dimensions=("D2",))

    # Omitting optional identifiers on GT or task remains allowed.
    anon_gt = deepcopy(gt)
    anon_gt.pop("case_id", None)
    anon_task = deepcopy(task)
    anon_task.pop("task_id", None)
    ok = evaluate_case(gen, task=anon_task, gt=anon_gt, output_dir=tmp_path / "anon_ok", dimensions=("D1", "D2"))
    assert ok["status"] == "completed"
    assert ok["dimensions"]["D1"]["status"] == "complete"
    assert ok["dimensions"]["D2"]["status"] == "complete"


def test_centerline_allocation_failure_raises_instead_of_fallback(tmp_path: Path, monkeypatch):
    thick_gen = _make_thick_layout()
    _, task, _ = _load_example()
    thick_task = deepcopy(task)
    thick_task["task_id"] = "thick_001"

    # Removing both wall_occupancy and outline cannot derive wall_centerline for D2 O2.
    no_walls_gen = deepcopy(thick_gen)
    no_walls_gen.pop("wall_occupancy", None)
    no_walls_gen.pop("outline", None)
    with pytest.raises(EvaluationError, match="Cannot derive wall_centerline"):
        evaluate_case(no_walls_gen, task=thick_task, output_dir=tmp_path / "no_walls", dimensions=("D2",))

    # Voronoi allocation failure must raise rather than silently falling back to net interiors.
    import D1_gt_fidelity.wall_allocation as wa_mod

    def _fail_alloc(*args, **kwargs):
        raise RuntimeError("simulated voronoi failure")

    monkeypatch.setattr(wa_mod, "allocate_face", _fail_alloc)
    with pytest.raises(EvaluationError, match="Voronoi wall-centerline allocation failed"):
        evaluate_case(thick_gen, task=thick_task, output_dir=tmp_path / "alloc_fail", dimensions=("D2",))


def test_inconsistent_openings_and_category_rejected(tmp_path: Path):
    gen, _, _ = _load_example()

    # 1. opening_category='none' with non-empty openings.
    c_none = deepcopy(gen)
    c_none["opening_category"] = "none"
    with pytest.raises(EvaluationError, match="opening_category='none'"):
        evaluate_case(c_none, output_dir=tmp_path / "bad_none")

    # 2. opening_category='doors' with windows still present.
    c_doors = deepcopy(gen)
    c_doors["opening_category"] = "doors"
    with pytest.raises(EvaluationError, match="opening_category='doors'"):
        evaluate_case(c_doors, output_dir=tmp_path / "bad_doors")

    # 3. Unknown opening kind.
    c_kind = deepcopy(gen)
    c_kind["openings"][0]["kind"] = "portal"
    with pytest.raises(EvaluationError, match="unsupported kind"):
        evaluate_case(c_kind, output_dir=tmp_path / "bad_kind")

    # 4. Unknown opening role.
    c_role = deepcopy(gen)
    c_role["openings"][0]["role"] = "secret"
    with pytest.raises(EvaluationError, match="unsupported role"):
        evaluate_case(c_role, output_dir=tmp_path / "bad_role")

    # 5. Duplicate opening ID.
    c_dup = deepcopy(gen)
    c_dup["openings"][1]["id"] = c_dup["openings"][0]["id"]
    with pytest.raises(EvaluationError, match="Duplicate opening id"):
        evaluate_case(c_dup, output_dir=tmp_path / "bad_dup")

    # 6. Unknown room_id reference in opening.
    c_room = deepcopy(gen)
    c_room["openings"][0]["room_ids"] = ["R99"]
    with pytest.raises(EvaluationError, match="unknown room_ids"):
        evaluate_case(c_room, output_dir=tmp_path / "bad_room")

    # 7. Malformed segment.
    c_seg = deepcopy(gen)
    c_seg["openings"][0]["segment"] = [[0.0, 0.0]]
    with pytest.raises(EvaluationError, match="segment"):
        evaluate_case(c_seg, output_dir=tmp_path / "bad_seg")

    # 8. In batch mode, one invalid case is recorded as failed without aborting good cases; CLI returns 2.
    batch_dir = tmp_path / "mixed_batch"
    batch_dir.mkdir()
    ok_case = {**deepcopy(gen), "case_id": "good_case"}
    bad_case = {**deepcopy(c_kind), "case_id": "bad_case"}
    (batch_dir / "good_case.json").write_text(json.dumps(ok_case), encoding="utf-8")
    (batch_dir / "bad_case.json").write_text(json.dumps(bad_case), encoding="utf-8")

    mixed_out = tmp_path / "mixed_out"
    rc = cli_main(["evaluate", "--submission", str(batch_dir), "--out", str(mixed_out)])
    assert rc == 2
    batch_summary = json.loads((mixed_out / "summary.json").read_text(encoding="utf-8"))
    assert batch_summary["status"] == "partial"
    assert batch_summary["completed_cases"] == 1
    assert batch_summary["failed_cases"] == 1
    assert batch_summary["mean_objective_overall_0_5"] is None


def test_d2_o5_matching_aligns_with_typed_door_connection(tmp_path: Path):
    """When two identical rooms of the same type both touch Kitchen, CP-SAT picks the one with the required door."""
    gen = {
        "case_id": "typed_match_001",
        "coordinates": {"unit": "m", "x": "right", "y": "down", "area_basis": "wall_centerline"},
        "opening_category": "doors",
        "outline": mapping(box(0.0, 0.0, 12.0, 4.0)),
        "entrance": {"opening_id": "O_entry", "segment": [[5.5, 0.0], [6.5, 0.0]]},
        "rooms": [
            {"id": "G_BR1", "type": "Bedroom", "geometry": mapping(box(0.0, 0.0, 4.0, 4.0))},
            {"id": "G_KI", "type": "Kitchen", "geometry": mapping(box(4.0, 0.0, 8.0, 4.0))},
            {"id": "G_BR2", "type": "Bedroom", "geometry": mapping(box(8.0, 0.0, 12.0, 4.0))},
        ],
        "openings": [
            {"id": "O_entry", "kind": "door", "role": "entry", "room_ids": ["G_KI"], "segment": [[5.5, 0.0], [6.5, 0.0]], "width_m": 1.0},
            # Only G_KI <-> G_BR2 has a door; G_KI <-> G_BR1 is wall-adjacent without a door.
            {"id": "O_d1", "kind": "door", "role": "interior", "room_ids": ["G_KI", "G_BR2"], "segment": [[8.0, 1.5], [8.0, 2.5]], "width_m": 1.0},
        ],
    }
    task = {
        "task_id": "typed_match_001",
        "rooms": [
            {"id": "T_BR1", "type": "Bedroom"},
            {"id": "T_BR2", "type": "Bedroom"},
            {"id": "T_KI", "type": "Kitchen"},
        ],
        "relations": {
            "adjacency_edges": [
                {"room_ids": ["T_KI", "T_BR1"], "door_connection": True},
            ]
        },
    }
    res = evaluate_case(
        gen,
        task=task,
        output_dir=tmp_path / "typed_match",
        dimensions=("D2",),
        used_task_fields=["room_counts", "relations"],
    )
    assert res["dimensions"]["D2"]["status"] == "complete"
    assert res["dimensions"]["D2"]["metric_summary"]["O5"]["score_0_1"] == 1.0
    matching = json.loads((tmp_path / "typed_match" / "matching.json").read_text(encoding="utf-8"))
    assert matching["pairs"]["T_BR1"] == "G_BR2"


def test_hardened_contracts_overwrite_protection_and_batch_completeness(tmp_path: Path):
    gen, task, gt = _load_example()

    # 1. --overwrite must never allow targeting source subdirectories like preprocessing/.
    with pytest.raises(ValueError, match="source directory"):
        evaluate_case(gen, output_dir=REPO_ROOT / "preprocessing", overwrite=True)

    # 2. Missing 'rooms' key on unrelated JSON must fail instead of scoring completed 0.0.
    with pytest.raises(EvaluationError, match="explicit 'rooms' list"):
        evaluate_case({"case_id": "bad_empty"}, output_dir=tmp_path / "no_rooms")

    # 3. Task unit:'cm' must be rejected even when generated omits coordinates.
    gen_no_coords = deepcopy(gen)
    gen_no_coords.pop("coordinates", None)
    cm_task = deepcopy(task)
    cm_task["coordinate_system"]["unit"] = "cm"
    with pytest.raises(EvaluationError, match="coordinates.unit"):
        evaluate_case(gen_no_coords, task=cm_task, output_dir=tmp_path / "cm_task", dimensions=("D2",))

    # 4. Zero-length opening segment & unknown entrance.opening_id rejected.
    zero_op = deepcopy(gen)
    zero_op["openings"][0]["segment"] = [[1.0, 0.0], [1.0, 0.0]]
    with pytest.raises(EvaluationError, match="non-zero length"):
        evaluate_case(zero_op, output_dir=tmp_path / "zero_op")

    bad_ent = deepcopy(gen)
    bad_ent["entrance"]["opening_id"] = "O_missing"
    with pytest.raises(EvaluationError, match="does not reference an entry"):
        evaluate_case(bad_ent, output_dir=tmp_path / "bad_ent")

    # 5. Stale external centerline_geometry must not override Voronoi derivation on net_room_interior.
    thick_gen = _make_thick_layout()
    thick_gen["rooms"][0]["centerline_geometry"] = mapping(box(0.0, 0.0, 50.0, 40.0))
    thick_task = deepcopy(task)
    thick_task["task_id"] = "thick_001"
    r_cl = evaluate_case(thick_gen, task=thick_task, output_dir=tmp_path / "cl_override", dimensions=("D2",))
    assert r_cl["dimensions"]["D2"]["score_0_1"] > 0.95

    # 6. Unknown used_task_fields key rejected (no silent typos).
    with pytest.raises(EvaluationError, match="Unknown field"):
        evaluate_case(
            gen,
            task=task,
            output_dir=tmp_path / "typo_field",
            dimensions=("D2",),
            input_condition="board1_graph_only",
            used_task_fields=["room_count"],
        )

    # 7. Unmatched --case-ids, explicit --tasks missing a case, and has_design=true missing file all fail explicitly.
    sub_dir = tmp_path / "sub_checks"
    (sub_dir / "cases" / "synthetic_001").mkdir(parents=True)
    (sub_dir / "cases" / "synthetic_001" / "generated.json").write_text(json.dumps(gen), encoding="utf-8")
    (sub_dir / "cases" / "synthetic_001" / "run_log.json").write_text(
        json.dumps(
            {
                "case_id": "synthetic_001",
                "input_condition": "board3_outline_and_rooms",
                "used_task_fields": ["outline", "entrance", "rooms", "room_counts", "relations", "relative_positions"],
                "status": "completed",
            }
        ),
        encoding="utf-8",
    )
    (sub_dir / "cases" / "synthetic_002").mkdir(parents=True)
    (sub_dir / "cases" / "synthetic_002" / "run_log.json").write_text(
        json.dumps(
            {
                "case_id": "synthetic_002",
                "input_condition": "board3_outline_and_rooms",
                "status": "failed",
                "failure_reason": "timeout",
            }
        ),
        encoding="utf-8",
    )
    (sub_dir / "manifest.json").write_text(
        json.dumps(
            {
                "model": "m",
                "input_condition": "board3_outline_and_rooms",
                "opening_category": "doors_windows",
                "cases": [
                    {
                        "case_id": "synthetic_001",
                        "status": "completed",
                        "has_design": True,
                        "generated": "cases/synthetic_001/generated.json",
                        "run_log": "cases/synthetic_001/run_log.json",
                    },
                    {
                        "case_id": "synthetic_002",
                        "status": "failed",
                        "has_design": False,
                        "run_log": "cases/synthetic_002/run_log.json",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="not found in submission"):
        evaluate_submission(sub_dir, output_dir=tmp_path / "out_nomatch", case_ids=["nonexistent_999"])

    empty_tasks = tmp_path / "empty_tasks"
    empty_tasks.mkdir()
    missing_task_res = evaluate_submission(sub_dir, tasks_path=empty_tasks, output_dir=tmp_path / "out_notask")
    assert missing_task_res["status"] == "failed"
    assert missing_task_res["failed_cases"] == 1

    # 8. Leaderboard zero-filled batch mean matches missing-design-as-zero denominator.
    tasks_ok = tmp_path / "tasks_ok"
    tasks_ok.mkdir()
    (tasks_ok / "synthetic_001.json").write_text(json.dumps(task), encoding="utf-8")
    zf_res = evaluate_submission(sub_dir, tasks_path=tasks_ok, output_dir=tmp_path / "out_zf")
    assert zf_res["status"] == "completed"
    assert zf_res["completed_cases"] == 1
    assert zf_res["missing_generated_cases"] == 1
    assert abs(zf_res["leaderboard_mean_objective_overall_0_5"] - zf_res["mean_objective_overall_0_5"] / 2.0) < 1e-3

    # 9. Corrupted ZIP returns clean CLI exit code 2 (no unhandled traceback).
    bad_zip = tmp_path / "corrupt.zip"
    bad_zip.write_bytes(b"not-a-zip")
    assert cli_main(["evaluate", "--submission", str(bad_zip), "--out", str(tmp_path / "out_bad_zip")]) == 2


def test_final_audit_regressions(tmp_path: Path):
    """Cover Round 3 audit regressions across adapter, runner, matching, and CSV export."""
    from plangrader.adapter import adapt_case_inputs

    gen, task, _ = _load_example()

    # 1. Clean task typed edge projection: door_connections vs open_connections only.
    typed_task = deepcopy(task)
    typed_task["relations"] = {
        "spatial_adjacent": [["R01", "R02"], ["R01", "R03"], ["R01", "R04"]],
        "adjacency_edges": [
            {"room_ids": ["R01", "R02"], "door_connection": True, "open_connection": True},
            {"room_ids": ["R01", "R03"], "door_connection": False, "open_connection": True},
            {"room_ids": ["R01", "R04"], "door_connection": False, "open_connection": False},
        ],
    }
    b_door = adapt_case_inputs(gen, task_doc=typed_task, input_condition="board1_graph_only", used_task_fields=["door_connections"])
    assert b_door["requirements"]["adjacent"] == [["R01", "R02"]]
    assert b_door["requirements"]["adjacency_conditions"] == [{"pair": ["R01", "R02"], "mode": "door"}]

    b_open = adapt_case_inputs(gen, task_doc=typed_task, input_condition="board1_graph_only", used_task_fields=["open_connections"])
    assert b_open["requirements"]["adjacent"] == [["R01", "R02"], ["R01", "R03"]]
    assert all(c["mode"] == "open" for c in b_open["requirements"]["adjacency_conditions"])

    # 2. Native d1_requirements/2.0 respects Board 1/3 used_task_fields filtering & Board 3 outline check.
    native_req = adapt_case_inputs(gen, task_doc=task)["requirements"]
    b_nat = adapt_case_inputs(gen, task_doc=native_req, input_condition="board1_graph_only", used_task_fields=["room_counts"])
    assert b_nat["requirements"]["room_type_count"] is True
    assert b_nat["requirements"]["relative"] == []
    assert b_nat["requirements"]["adjacent"] == []
    assert "outline" not in b_nat["requirements"] and "entrance" not in b_nat["requirements"]
    assert all("area" not in r and "absolute" not in r for r in b_nat["requirements"]["rooms"])

    no_outline_task = deepcopy(task)
    no_outline_task.pop("outline", None)
    with pytest.raises(EvaluationError, match="must provide 'outline'"):
        adapt_case_inputs(
            gen,
            task_doc=no_outline_task,
            input_condition="board3_outline_and_rooms",
            used_task_fields=["outline", "room_counts"],
        )

    # 3. Floating detached wall block at 0.10 m distance fails centerline derivation.
    float_gen = {
        "case_id": "synthetic_001",
        "coordinates": {"unit": "m", "x": "right", "y": "down", "area_basis": "net_room_interior"},
        "opening_category": "none",
        "rooms": [{"id": "R01", "type": "LivingRoom", "geometry": mapping(box(0, 0, 1, 1))}],
        "wall_occupancy": mapping(box(1.10, 0, 2.10, 1)),
    }
    with pytest.raises(EvaluationError, match="detached floating wall area"):
        adapt_case_inputs(float_gen, task_doc=task, input_condition="board1_graph_only", used_task_fields=["room_areas"])

    # 4. All-missing-design batch reports 0.0 (not None) for leaderboard zero-filled means;
    #    manifest opening_category is preserved without downgrading to 'none';
    #    --overwrite rejects input subdirectories and .git; lazy GT skips corrupt GT when D1 omitted.
    all_miss_dir = tmp_path / "all_miss"
    (all_miss_dir / "cases" / "c1").mkdir(parents=True)
    (all_miss_dir / "cases" / "c1" / "run_log.json").write_text(
        json.dumps({"case_id": "c1", "status": "failed", "failure_reason": "oom"}),
        encoding="utf-8",
    )
    (all_miss_dir / "manifest.json").write_text(
        json.dumps(
            {
                "model": "m",
                "input_condition": "board2_outline_only",
                "opening_category": "doors_windows",
                "cases": [{"case_id": "c1", "status": "failed", "has_design": False, "run_log": "cases/c1/run_log.json"}],
            }
        ),
        encoding="utf-8",
    )
    bad_gt = tmp_path / "corrupt_gt.json"
    bad_gt.write_text("{not json", encoding="utf-8")
    res_miss = evaluate_submission(
        all_miss_dir,
        gt_path=bad_gt,
        output_dir=tmp_path / "out_all_miss",
        dimensions=("D3", "D4", "D5", "D6"),
    )
    assert res_miss["status"] == "completed"
    assert res_miss["leaderboard_mean_objective_overall_0_5"] == 0.0
    assert res_miss["dimension_summary"]["D3"]["zero_filled_mean_score_0_5"] == 0.0
    assert res_miss["dimension_summary"]["D5"]["zero_filled_mean_score_0_5"] == 0.0

    with pytest.raises(ValueError, match="overlap input path"):
        evaluate_submission(all_miss_dir, output_dir=all_miss_dir / "cases", overwrite=True)

    # 5. Manifest opening_category does not downgrade to 'none' when openings=[].
    no_cat_gen = deepcopy(gen)
    no_cat_gen.pop("opening_category", None)
    no_cat_gen["openings"] = []
    no_cat_gen.pop("entrance", None)
    b_keep = adapt_case_inputs(no_cat_gen, manifest_opening_category="doors_windows")
    assert b_keep["opening_category"] == "doors_windows"

    # 6. Explicit null coordinate values and negative width_m alongside effective_width are rejected.
    bad_coord_task = deepcopy(task)
    bad_coord_task["coordinate_system"]["unit"] = None
    with pytest.raises(EvaluationError, match="coordinates.unit"):
        adapt_case_inputs(gen, task_doc=bad_coord_task)

    bad_width_gen = deepcopy(gen)
    bad_width_gen["openings"][0]["effective_width"] = 1.0
    bad_width_gen["openings"][0]["width_m"] = -1.0
    with pytest.raises(EvaluationError, match="invalid width_m"):
        adapt_case_inputs(bad_width_gen)

    # 7. Formula-like case_id is neutralized in scores.csv.
    csv_path = tmp_path / "formula.csv"
    runner_mod._write_scores_csv(
        csv_path,
        [{"case_id": "=CMD()", "status": "completed", "opening_category": "none", "dimensions": {}}],
        ("D3",),
    )
    assert "'=CMD()" in csv_path.read_text(encoding="utf-8")


