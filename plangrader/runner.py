"""Unified objective evaluation runner for single floor plans and batch submissions.

Supports:
- Single floor plan evaluation (``evaluate_case``)
- Batch evaluation of website ``submission.zip`` archives, unpacked submission folders,
  or generic directories of floor plan JSON files (``evaluate_submission``)
- Optional task briefs (``housebench-planexam.zip`` or folder) for D2
- Optional ground-truth layouts (folder or ZIP) for D1
- Standalone objective evaluation independent of any specific benchmark roster
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from copy import deepcopy
import csv
import hashlib
import importlib
import json
import math
import multiprocessing
import os
from pathlib import Path, PurePosixPath
import re
import shutil
from typing import Any
import zipfile

from .adapter import adapt_case_inputs

ALL_DIMENSIONS: tuple[str, ...] = ("D1", "D2", "D3", "D4", "D5", "D6")
QUALITY_DIMENSIONS: tuple[str, ...] = ("D2", "D3", "D4", "D5", "D6")

MAX_ZIP_FILES = 20_000
MAX_ZIP_MEMBER_BYTES = 32 * 1024 * 1024
MAX_ZIP_TOTAL_BYTES = 512 * 1024 * 1024

_WINDOWS_RESERVED_NAMES = frozenset(
    {
        "CON",
        "PRN",
        "AUX",
        "NUL",
        *(f"COM{i}" for i in range(1, 10)),
        *(f"LPT{i}" for i in range(1, 10)),
    }
)
_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_UNSAFE_CASE_ID_CHARS = frozenset('/\\:*?"<>|\x00')

DEFAULT_CONFIG: dict[str, Any] = {
    "matching_time_limit_s": 60.0,
    "validity_config": None,
    "D1": None,
    "D3": None,
    "D4": None,
    "D5": {
        "agent_radius_m": 0.30,
        "agent_basis": "confirmed_development_proxy_radius_0.30_m",
        "allow_development_scale": True,
        "release_status": "development",
    },
    "D6": {
        "allow_development_scale": True,
        "release_status": "development",
    },
}

_EVALUATOR_MODULES = {
    "D1": "D1_gt_fidelity.evaluator",
    "D2": "D2_requirement_satisfaction.evaluator",
    "D3": "D3_room_rationality.evaluator",
    "D4": "D4_spatial_organization.evaluator",
    "D5": "D5_circulation_accessibility.evaluator",
    "D6": "D6_daylight_ventilation.evaluator",
}

_UNIT_PREP_MODULES = {
    "D3": "preprocessing.room_units",
    "D4": "preprocessing.organization_units",
    "D5": "preprocessing.circulation_units",
    "D6": "preprocessing.environment_units",
}


def _merge_config(override: dict[str, Any] | None) -> dict[str, Any]:
    cfg = deepcopy(DEFAULT_CONFIG)
    if not override:
        return cfg
    for key, val in override.items():
        if key in {"D5", "D6"} and isinstance(val, dict):
            cfg[key].update(deepcopy(val))
        else:
            cfg[key] = deepcopy(val)
    return cfg


def _load_json_or_dict(value: dict | str | Path | None) -> dict | None:
    if value is None:
        return None
    if isinstance(value, dict):
        return value
    return json.loads(Path(value).read_text(encoding="utf-8-sig"))


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _finite_float(value: Any) -> float | None:
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _safe_case_id(raw: Any) -> str:
    if not isinstance(raw, str):
        raise ValueError(f"Invalid case_id (expected non-empty string): {raw!r}")
    cid = raw.strip()
    if not cid or cid != raw or cid in {".", ".."} or len(cid) > 128:
        raise ValueError(f"Invalid case_id: {raw!r}")
    if cid.endswith(".") or cid.endswith(" "):
        raise ValueError(f"Invalid case_id (trailing dot or space): {raw!r}")
    if any(ch in _UNSAFE_CASE_ID_CHARS or ord(ch) < 32 for ch in cid):
        raise ValueError(f"Unsafe characters in case_id: {raw!r}")
    if cid.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES:
        raise ValueError(f"Reserved filesystem name in case_id: {raw!r}")
    return cid


def _safe_subpath(root: Path, rel: Any, *, field: str) -> Path:
    if not isinstance(rel, str) or not rel.strip() or rel != rel.strip() or "\x00" in rel:
        raise ValueError(f"Invalid relative path in {field}: {rel!r}")
    normalized = rel.replace("\\", "/")
    if normalized.startswith("/") or _DRIVE_PREFIX_RE.match(normalized):
        raise ValueError(f"Absolute path not permitted in {field}: {rel!r}")
    posix = PurePosixPath(normalized)
    if posix.is_absolute() or any(part == ".." for part in posix.parts):
        raise ValueError(f"Path traversal not permitted in {field}: {rel!r}")
    root_resolved = root.resolve()
    candidate = (root_resolved / Path(*posix.parts)).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise ValueError(f"Resolved path escapes root directory in {field}: {rel!r}")
    return candidate


def _normalize_zip_member(member: str) -> str:
    if not isinstance(member, str) or not member or "\x00" in member:
        raise ValueError(f"Invalid ZIP member name: {member!r}")
    normalized = member.replace("\\", "/")
    if normalized.startswith("/") or _DRIVE_PREFIX_RE.match(normalized):
        raise ValueError(f"Absolute ZIP member path is not permitted: {member!r}")
    is_dir = normalized.endswith("/")
    raw_parts = [p for p in normalized.split("/") if p and p != "."]
    if any(part == ".." for part in raw_parts):
        raise ValueError(f"Path traversal in ZIP member is not permitted: {member!r}")
    canonical = "/".join(raw_parts)
    if is_dir:
        return canonical + "/"
    return canonical


def _resolve_zip_rel(prefix: str, rel: Any, *, field: str) -> str:
    if not isinstance(rel, str) or not rel.strip() or rel != rel.strip() or "\x00" in rel:
        raise ValueError(f"Invalid relative path in {field}: {rel!r}")
    normalized = rel.replace("\\", "/")
    if normalized.startswith("/") or _DRIVE_PREFIX_RE.match(normalized):
        raise ValueError(f"Absolute path not permitted in {field}: {rel!r}")
    parts = [p for p in normalized.split("/") if p and p != "."]
    if not parts or any(part == ".." for part in parts):
        raise ValueError(f"Path traversal not permitted in {field}: {rel!r}")
    joined = (prefix + "/".join(parts)) if prefix else "/".join(parts)
    return _normalize_zip_member(joined)


class _ZipBudget:
    """Enforce bounded decompression and file-count limits when reading ZIP archives."""

    def __init__(
        self,
        *,
        max_files: int | None = None,
        max_member_bytes: int | None = None,
        max_total_bytes: int | None = None,
    ) -> None:
        self.max_files = MAX_ZIP_FILES if max_files is None else max_files
        self.max_member_bytes = MAX_ZIP_MEMBER_BYTES if max_member_bytes is None else max_member_bytes
        self.max_total_bytes = MAX_ZIP_TOTAL_BYTES if max_total_bytes is None else max_total_bytes
        self.total_bytes = 0

    def index_members(self, zf: zipfile.ZipFile) -> dict[str, zipfile.ZipInfo]:
        infos = zf.infolist()
        if len(infos) > self.max_files:
            raise ValueError(f"ZIP archive contains {len(infos)} entries, exceeding limit of {self.max_files}")
        members: dict[str, zipfile.ZipInfo] = {}
        for info in infos:
            norm = _normalize_zip_member(info.filename)
            if not norm or norm.endswith("/"):
                continue
            if norm in members:
                raise ValueError(f"Duplicate ZIP member path: {norm!r}")
            members[norm] = info
        return members

    def read_json(self, zf: zipfile.ZipFile, info: zipfile.ZipInfo) -> Any:
        if info.file_size > self.max_member_bytes:
            raise ValueError(
                f"ZIP member {info.filename!r} declared size ({info.file_size} bytes) "
                f"exceeds limit ({self.max_member_bytes} bytes)"
            )
        with zf.open(info, "r") as handle:
            data = handle.read(self.max_member_bytes + 1)
        if len(data) > self.max_member_bytes:
            raise ValueError(
                f"ZIP member {info.filename!r} decompressed size exceeds limit ({self.max_member_bytes} bytes)"
            )
        self.total_bytes += len(data)
        if self.total_bytes > self.max_total_bytes:
            raise ValueError(
                f"Total decompressed bytes read from ZIP ({self.total_bytes}) "
                f"exceeds limit ({self.max_total_bytes} bytes)"
            )
        return json.loads(data.decode("utf-8-sig"))


def _source_metadata(src: Path) -> dict[str, Any]:
    """Return non-identifying source metadata (no local filesystem paths)."""
    if src.is_file():
        digest_sha256 = hashlib.sha256()
        with src.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                digest_sha256.update(chunk)
        return {
            "source_name": src.name,
            "source_kind": "zip" if src.suffix.lower() == ".zip" else "file",
            "source_sha256": digest_sha256.hexdigest(),
        }
    return {
        "source_name": src.name,
        "source_kind": "directory",
    }


_PROTECTED_REPO_DIRS = frozenset(
    {
        ".git",
        "plangrader",
        "preprocessing",
        "subjective_evaluation",
        "D1_gt_fidelity",
        "D2_requirement_satisfaction",
        "D3_room_rationality",
        "D4_spatial_organization",
        "D5_circulation_accessibility",
        "D6_daylight_ventilation",
        "examples",
        "tests",
        "assets",
    }
)

_ABS_WIN_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s'\",;)\]}]+")
_ABS_POSIX_PATH_RE = re.compile(r"/(?:mnt|home|Users|tmp|var|opt|etc|root|usr)/[^\s'\",;)\]}]+")


def _sanitize_error_text(message: str, sensitive_roots: list[Path] | None = None) -> str:
    """Replace local absolute paths in persisted error messages with basenames/placeholders."""
    out = str(message)
    for root in sensitive_roots or []:
        for variant in {str(root), root.as_posix()}:
            if variant and variant in out:
                out = out.replace(variant, root.name or "<path>")
    out = _ABS_WIN_PATH_RE.sub(lambda m: PurePosixPath(m.group(0).replace("\\", "/")).name or "<path>", out)
    out = _ABS_POSIX_PATH_RE.sub(lambda m: PurePosixPath(m.group(0)).name or "<path>", out)
    return out


def _validate_output_dir(
    output_dir: str | Path,
    *,
    overwrite: bool,
    protected_inputs: list[Path],
) -> Path:
    out_root = Path(output_dir).resolve()
    repo_root = Path(__file__).resolve().parent.parent
    if ".git" in out_root.parts or (out_root / ".git").exists():
        raise ValueError("Output directory must not target a Git repository or .git metadata directory")
    if out_root == repo_root or repo_root.is_relative_to(out_root):
        raise ValueError(f"Output directory must not target or contain the repository root: {out_root.name}")
    for sub_name in _PROTECTED_REPO_DIRS:
        pkg_dir = (repo_root / sub_name).resolve()
        if pkg_dir.exists() and (
            out_root == pkg_dir or out_root.is_relative_to(pkg_dir) or pkg_dir.is_relative_to(out_root)
        ):
            raise ValueError(f"Output directory must not target or overlap source directory: {sub_name}")
    for inp in protected_inputs:
        resolved_inp = inp.resolve()
        if (
            out_root == resolved_inp
            or resolved_inp.is_relative_to(out_root)
            or out_root.is_relative_to(resolved_inp)
        ):
            raise ValueError(f"Output directory must not overlap input path: {resolved_inp.name}")
    if out_root.exists():
        if not out_root.is_dir():
            raise FileExistsError(f"Output path exists and is not a directory: {out_root.name}")
        if any(out_root.iterdir()) and not overwrite:
            raise FileExistsError(
                f"Output directory is not empty: {out_root.name}. "
                "Use a new directory or pass overwrite=True (--overwrite)."
            )
    return out_root


def _prepare_output_dir(out_root: Path, *, overwrite: bool) -> None:
    if out_root.exists():
        if any(out_root.iterdir()):
            if not overwrite:
                raise FileExistsError(
                    f"Output directory is not empty: {out_root.name}. "
                    "Use a new directory or pass overwrite=True (--overwrite)."
                )
            for child in list(out_root.iterdir()):
                if child.is_dir() and not child.is_symlink():
                    shutil.rmtree(child)
                else:
                    child.unlink()
    else:
        out_root.mkdir(parents=True, exist_ok=True)


def _normalize_d1(raw: dict) -> dict[str, Any]:
    status = raw.get("status") or "evaluation_error"
    metrics_raw = raw.get("metrics") or {}
    metric_summary: dict[str, Any] = {}
    for key, entry in metrics_raw.items():
        if not isinstance(entry, dict):
            continue
        row: dict[str, Any] = {
            "status": entry.get("status", "not_evaluated"),
            "score_0_1": _finite_float(entry.get("normalized")),
        }
        if entry.get("reason"):
            row["reason"] = entry["reason"]
        if "components" in entry and isinstance(entry["components"], dict):
            row["components"] = {
                ck: _finite_float(cv.get("normalized"))
                for ck, cv in entry["components"].items()
                if isinstance(cv, dict)
            }
        metric_summary[key] = row

    score_0_1 = _finite_float(raw.get("score_0_1")) if status == "complete" else None
    score_0_5 = round(5.0 * score_0_1, 4) if score_0_1 is not None else None
    return {
        "dimension": "D1",
        "dimension_key": "gt_fidelity",
        "status": status,
        "score_0_1": score_0_1,
        "score_0_5": score_0_5,
        "metric_summary": metric_summary,
        "reason": raw.get("reason"),
    }


def _normalize_d2(raw: dict, matching_id: str | None) -> dict[str, Any]:
    if "error" in raw and raw.get("status") != "complete":
        err = raw.get("error")
        reason = err.get("message") if isinstance(err, dict) else str(err)
        return {
            "dimension": "D2",
            "dimension_key": "requirement_satisfaction",
            "status": raw.get("status") or "evaluation_error",
            "score_0_1": None,
            "score_0_5": None,
            "matching_id": matching_id,
            "metric_summary": {},
            "reason": reason,
        }
    scores = raw.get("metric_scores") or {}
    metric_summary = {
        k: {"status": "complete" if _finite_float(v) is not None else "not_evaluated", "score_0_1": _finite_float(v)}
        for k, v in scores.items()
    }
    score_0_1 = _finite_float(raw.get("score_01", raw.get("score_0_1")))
    status = "complete" if score_0_1 is not None else (raw.get("status") or "evaluation_error")
    score_0_5 = round(5.0 * score_0_1, 4) if (status == "complete" and score_0_1 is not None) else None
    return {
        "dimension": "D2",
        "dimension_key": "requirement_satisfaction",
        "status": status,
        "score_0_1": score_0_1 if status == "complete" else None,
        "score_0_5": score_0_5,
        "matching_id": raw.get("matching_id", matching_id),
        "metric_summary": metric_summary,
        "reason": raw.get("reason"),
    }


def _normalize_d3_to_d6(dimension: str, summarized: dict, matching_id: str | None) -> dict[str, Any]:
    status = summarized.get("status") or "evaluation_error"
    score_0_1 = _finite_float(summarized.get("score_0_1")) if status == "complete" else None
    score_0_5 = round(5.0 * score_0_1, 4) if score_0_1 is not None else None
    mode = summarized.get("evaluation_mode") or "objective_only"
    out: dict[str, Any] = {
        "dimension": dimension,
        "dimension_key": summarized.get("dimension_key"),
        "evaluation_mode": mode,
        "status": status,
        "score_0_1": score_0_1,
        "score_0_5": score_0_5,
        "matching_id": summarized.get("matching_id", matching_id),
        "metric_summary": deepcopy(summarized.get("metric_summary") or {}),
        "reason": summarized.get("reason"),
    }
    if mode == "full":
        obj_0_1 = _finite_float(summarized.get("objective_score_0_1")) if status == "complete" else None
        sub_0_1 = _finite_float(summarized.get("subjective_score_0_1")) if status == "complete" else None
        out["objective_score_0_1"] = obj_0_1
        out["objective_score_0_5"] = round(5.0 * obj_0_1, 4) if obj_0_1 is not None else None
        out["subjective_score_0_1"] = sub_0_1
        out["subjective_score_0_5"] = round(5.0 * sub_0_1, 4) if sub_0_1 is not None else None
        out["subjective_review"] = deepcopy(summarized.get("subjective_review"))
    return out


def _configure_worker_env() -> None:
    os.environ.setdefault("MPLBACKEND", "Agg")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def evaluate_case(
    generated: dict | str | Path,
    *,
    task: dict | str | Path | None = None,
    gt: dict | str | Path | None = None,
    output_dir: str | Path,
    dimensions: tuple[str, ...] | list[str] = ALL_DIMENSIONS,
    config: dict[str, Any] | None = None,
    input_condition: str | None = None,
    used_task_fields: list[str] | set[str] | None = None,
    overwrite: bool = False,
    manifest_opening_category: str | None = None,
    subjective: bool = False,
    judge: Any = None,
    subjective_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate a single floor plan across requested dimensions (D1-D6).

    - ``D1`` runs when ``gt`` is provided; otherwise marked ``not_applicable``.
    - ``D2`` runs when ``task`` is provided and has active fields; otherwise marked ``not_applicable``.
    - ``D3`` and ``D4`` always run on any valid floor plan.
    - ``D5`` runs when ``opening_category`` is ``doors`` or ``doors_windows``.
    - ``D6`` runs when ``opening_category`` is ``doors_windows``.
    - When ``subjective=True``, ``D3-D6`` also run blind MLLM review via ``judge`` and combine objective metrics with ``S``.
    """
    _configure_worker_env()

    dims = tuple(d for d in ALL_DIMENSIONS if d in dimensions)
    if not dims:
        raise ValueError(f"No valid dimensions requested; choose from {ALL_DIMENSIONS}")
    unknown_dims = set(dimensions) - set(ALL_DIMENSIONS)
    if unknown_dims:
        raise ValueError(f"Unknown dimensions: {sorted(unknown_dims)}")

    judge_runner = None
    if subjective and any(d in {"D3", "D4", "D5", "D6"} for d in dims):
        from subjective_evaluation.client import OpenAICompatibleJudge, coerce_judge
        from subjective_evaluation.open_review import policy_config

        if subjective_policy is not None:
            policy_config(subjective_policy)
        judge_runner = coerce_judge(judge)
        if isinstance(judge_runner, OpenAICompatibleJudge):
            judge_runner.validate_ready()

    protected = [Path(p) for p in (generated, task, gt) if isinstance(p, (str, Path))]
    out_root = _validate_output_dir(output_dir, overwrite=overwrite, protected_inputs=protected)

    cfg = _merge_config(config)
    gen_doc = _load_json_or_dict(generated)
    task_doc = _load_json_or_dict(task)
    gt_doc = _load_json_or_dict(gt) if "D1" in dims else None

    bundle = adapt_case_inputs(
        gen_doc,
        task_doc=task_doc,
        gt_doc=gt_doc,
        input_condition=input_condition,
        used_task_fields=used_task_fields,
        include_gt=("D1" in dims),
        manifest_opening_category=manifest_opening_category,
    )
    _prepare_output_dir(out_root, overwrite=overwrite)

    case_id = bundle["case_id"]
    req = bundle["requirements"]
    gen = bundle["generated"]

    # Compute or load frozen room matching once and share across D2-D6.
    matching: dict[str, Any] | None = None
    matching_error: Exception | None = None
    if any(d != "D1" for d in dims):
        try:
            if bundle["matching_stub"] is not None:
                matching = bundle["matching_stub"]
            else:
                from preprocessing.matching import preprocess

                matching = preprocess(
                    req,
                    gen,
                    None,
                    time_limit_s=cfg["matching_time_limit_s"],
                    spatial_context=bundle["spatial_context"],
                    validity_config=cfg["validity_config"],
                )
            if not matching.get("frozen"):
                raise ValueError(str(matching.get("error") or matching.get("status") or "matching_not_frozen"))
            _write_json(out_root / "matching.json", matching)
        except Exception as exc:
            matching_error = exc

    matching_id = matching.get("matching_id") if isinstance(matching, dict) else None
    dim_results: dict[str, dict[str, Any]] = {}

    for dim in dims:
        dim_dir = out_root / dim
        dim_dir.mkdir(parents=True, exist_ok=True)
        try:
            if dim == "D1":
                if not bundle["has_gt"]:
                    res = {
                        "dimension": "D1",
                        "dimension_key": "gt_fidelity",
                        "status": "not_applicable",
                        "score_0_1": None,
                        "score_0_5": None,
                        "metric_summary": {},
                        "reason": "no_ground_truth_provided",
                    }
                else:
                    evaluator = importlib.import_module(_EVALUATOR_MODULES["D1"])
                    obj_dir = dim_dir / "objective"
                    raw = evaluator.evaluate(bundle["similarity"], bundle["reference"], obj_dir, cfg["D1"])
                    _write_json(dim_dir / "raw_result.json", raw)
                    res = _normalize_d1(raw)
            elif dim == "D2":
                if not bundle["has_task"]:
                    res = {
                        "dimension": "D2",
                        "dimension_key": "requirement_satisfaction",
                        "status": "not_applicable",
                        "score_0_1": None,
                        "score_0_5": None,
                        "matching_id": matching_id,
                        "metric_summary": {},
                        "reason": bundle.get("task_inactive_reason") or "no_task_brief_provided",
                    }
                else:
                    if matching_error is not None:
                        raise matching_error
                    evaluator = importlib.import_module(_EVALUATOR_MODULES["D2"])
                    raw = evaluator.evaluate(
                        req,
                        gen,
                        None,
                        matching,
                        bundle["spatial_context"],
                        cfg["validity_config"],
                    )
                    _write_json(dim_dir / "raw_result.json", raw)
                    res = _normalize_d2(raw, matching_id)
            else:
                if matching_error is not None:
                    raise matching_error
                prep = importlib.import_module(_UNIT_PREP_MODULES[dim])
                evaluator = importlib.import_module(_EVALUATOR_MODULES[dim])
                packet = prep.prepare(
                    req,
                    gen,
                    matching,
                    bundle[f"{dim}_context"],
                    None,
                    cfg["validity_config"],
                )
                _write_json(dim_dir / "units.json", packet)
                obj_dir = dim_dir / "objective"
                if dim == "D3":
                    obj = evaluator.objective(packet, obj_dir, cfg["D3"], cfg["validity_config"])
                else:
                    obj = evaluator.objective(packet, obj_dir, cfg[dim])
                if subjective:
                    from subjective_evaluation.client import review_dimension

                    _, validated_sub = review_dimension(
                        packet,
                        obj,
                        dim,
                        dim_dir / "subjective",
                        judge=judge_runner,
                        policy=subjective_policy,
                    )
                    summarized = evaluator.summarize(obj, subjective=validated_sub, include_subjective=True)
                else:
                    summarized = evaluator.summarize(obj)
                _write_json(dim_dir / "summary.json", summarized)
                res = _normalize_d3_to_d6(dim, summarized, matching_id)
        except Exception as exc:
            code = getattr(exc, "code", None) or "evaluation_error"
            res = {
                "dimension": dim,
                "status": code,
                "score_0_1": None,
                "score_0_5": None,
                "matching_id": matching_id if dim != "D1" else None,
                "metric_summary": {},
                "reason": _sanitize_error_text(str(exc), [out_root, *protected]),
                "error_type": type(exc).__name__,
            }
        if isinstance(res.get("reason"), str):
            res["reason"] = _sanitize_error_text(res["reason"], [out_root, *protected])
        _write_json(dim_dir / "result.json", res)
        dim_results[dim] = res

    failed_dimensions = [
        d for d in dims if dim_results[d]["status"] not in {"complete", "not_applicable"}
    ]
    completed_dimensions = [
        d for d in dims if dim_results[d]["status"] == "complete"
    ]
    if not failed_dimensions:
        case_status = "completed"
        overall_included = [
            d
            for d in QUALITY_DIMENSIONS
            if d in dim_results and dim_results[d]["status"] == "complete" and dim_results[d]["score_0_1"] is not None
        ]
        quality_scores_01 = [dim_results[d]["score_0_1"] for d in overall_included]
        overall_01 = math.fsum(quality_scores_01) / len(quality_scores_01) if quality_scores_01 else None
        overall_05 = round(5.0 * overall_01, 4) if overall_01 is not None else None
        obj_only_scores_01 = [
            dim_results[d].get("objective_score_0_1", dim_results[d]["score_0_1"])
            for d in overall_included
            if dim_results[d].get("objective_score_0_1", dim_results[d]["score_0_1"]) is not None
        ]
        objective_overall_01 = (
            math.fsum(obj_only_scores_01) / len(obj_only_scores_01)
            if (len(obj_only_scores_01) == len(overall_included) and obj_only_scores_01)
            else None
        )
        objective_overall_05 = round(5.0 * objective_overall_01, 4) if objective_overall_01 is not None else None
    else:
        case_status = "partial" if completed_dimensions else "failed"
        overall_included = []
        overall_01 = None
        overall_05 = None
        objective_overall_01 = None
        objective_overall_05 = None

    summary = {
        "schema": "plangrader_case_result/1.0",
        "case_id": case_id,
        "evaluation_mode": "full" if subjective else "objective_only",
        "status": case_status,
        "failed_dimensions": failed_dimensions,
        "opening_category": bundle["opening_category"],
        "has_task": bundle["has_task"],
        "has_gt": bundle["has_gt"],
        "matching_id": matching_id,
        "overall_0_1": overall_01,
        "overall_0_5": overall_05,
        "objective_overall_0_1": objective_overall_01,
        "objective_overall_0_5": objective_overall_05,
        "overall_dimensions_included": overall_included,
        "dimensions": dim_results,
    }
    _write_json(out_root / "case_summary.json", summary)
    return summary


# ---------------------------------------------------------------------------
# Batch / Archive Ingestion Helpers
# ---------------------------------------------------------------------------

class _JsonArchiveIndex:
    """Read JSON files by ``case_id`` from either a directory or a ZIP archive."""

    def __init__(self, source: Path, *, preferred_filenames: tuple[str, ...]) -> None:
        self.source = Path(source).resolve()
        self.is_zip = self.source.is_file() and self.source.suffix.lower() == ".zip"
        self._index: dict[str, str] = {}
        self._seen_casefold: dict[str, str] = {}
        self._zip_infos: dict[str, zipfile.ZipInfo] = {}
        self._budget = _ZipBudget()

        if self.is_zip:
            with zipfile.ZipFile(self.source) as zf:
                member_map = self._budget.index_members(zf)
                self._zip_infos = member_map
                for member in sorted(member_map):
                    parts = member.split("/")
                    if not parts or parts[0] == "__MACOSX":
                        continue
                    fname = parts[-1]
                    if not fname.lower().endswith(".json"):
                        continue
                    if fname in preferred_filenames and len(parts) >= 2:
                        cid = _safe_case_id(parts[-2])
                        self._register(cid, member)
                    elif fname not in {"manifest.json", "run_log.json", "summary.json"}:
                        cid = _safe_case_id(Path(fname).stem)
                        self._register(cid, member)
        elif self.source.is_dir():
            for path in sorted(self.source.rglob("*.json")):
                resolved = path.resolve()
                if not resolved.is_relative_to(self.source):
                    raise ValueError(f"Symlink escapes archive directory: {path.name}")
                fname = path.name
                rel = path.relative_to(self.source).as_posix()
                if fname in preferred_filenames and path.parent != self.source:
                    cid = _safe_case_id(path.parent.name)
                    self._register(cid, rel)
                elif fname not in {"manifest.json", "run_log.json", "summary.json"}:
                    cid = _safe_case_id(path.stem)
                    self._register(cid, rel)
        else:
            raise FileNotFoundError(f"Path does not exist: {self.source.name}")

    def _register(self, case_id: str, locator: str) -> None:
        key = case_id.casefold()
        if key in self._seen_casefold:
            raise ValueError(
                f"Duplicate case_id in {self.source.name}: {case_id!r} conflicts with {self._seen_casefold[key]!r}"
            )
        self._seen_casefold[key] = case_id
        self._index[case_id] = locator

    def has(self, case_id: str) -> bool:
        return case_id in self._index

    def read(self, case_id: str) -> dict | None:
        key = self._index.get(case_id)
        if key is None:
            return None
        if self.is_zip:
            with zipfile.ZipFile(self.source) as zf:
                return self._budget.read_json(zf, self._zip_infos[key])
        target = _safe_subpath(self.source, key, field="archive_entry")
        return json.loads(target.read_text(encoding="utf-8-sig"))


def _check_unique_case_id(seen_casefold: dict[str, str], case_id: str) -> None:
    key = case_id.casefold()
    if key in seen_casefold:
        raise ValueError(
            f"Duplicate case_id (or case-insensitive path collision): {case_id!r} conflicts with {seen_casefold[key]!r}"
        )
    seen_casefold[key] = case_id


def _parse_manifest_entry_status(entry: dict[str, Any], cid: str) -> tuple[bool, str]:
    """Strictly parse manifest case status and has_design without bool-string or null coercion."""
    has_key = "has_design" in entry
    status_key = "status" in entry
    if not has_key and not status_key:
        raise ValueError(f"Manifest entry {cid!r} must declare 'status' ('completed'/'failed') or boolean 'has_design'")
    has_raw = entry["has_design"] if has_key else None
    status_raw = entry["status"] if status_key else None
    if has_key and not isinstance(has_raw, bool):
        raise ValueError(f"Manifest entry {cid!r} 'has_design' must be a JSON boolean (got {has_raw!r})")
    if status_key and (not isinstance(status_raw, str) or status_raw not in {"completed", "failed"}):
        raise ValueError(f"Manifest entry {cid!r} 'status' must be 'completed' or 'failed' (got {status_raw!r})")
    if has_key and status_key:
        if has_raw and status_raw == "failed":
            raise ValueError(f"Manifest entry {cid!r} has conflicting status='failed' and has_design=true")
        if (not has_raw) and status_raw == "completed":
            raise ValueError(f"Manifest entry {cid!r} has conflicting status='completed' and has_design=false")
    has_design = has_raw if has_key else (status_raw == "completed")
    status = status_raw if status_key else ("completed" if has_design else "failed")
    return has_design, status


def _validate_manifest_generated(gen_doc: Any, cid: str, *, manifest_opening_category: Any = None) -> dict[str, Any]:
    if not isinstance(gen_doc, dict):
        raise ValueError(f"Generated layout for case {cid!r} must be a JSON object")
    explicit = gen_doc.get("case_id")
    if explicit is not None:
        explicit_id = _safe_case_id(str(explicit))
        if explicit_id != cid:
            raise ValueError(
                f"Manifest case_id {cid!r} conflicts with generated layout case_id {explicit_id!r}"
            )
    else:
        gen_doc = {**gen_doc, "case_id": cid}
    if manifest_opening_category is not None and gen_doc.get("opening_category") is not None:
        if gen_doc["opening_category"] != manifest_opening_category:
            raise ValueError(
                f"Case {cid!r} generated opening_category ({gen_doc['opening_category']!r}) "
                f"conflicts with manifest opening_category ({manifest_opening_category!r})"
            )
    return gen_doc


def _validate_manifest_runlog(
    rlog: Any,
    cid: str,
    *,
    expected_status: str,
    manifest_input_condition: Any,
) -> Any:
    if not isinstance(rlog, dict):
        raise ValueError(f"Case {cid!r} run_log.json must be a JSON object")
    if rlog.get("case_id") is not None and str(rlog["case_id"]) != cid:
        raise ValueError(f"Case {cid!r} run_log.json case_id ({rlog['case_id']!r}) conflicts with manifest case_id")
    if manifest_input_condition is not None and rlog.get("input_condition") is not None:
        if rlog["input_condition"] != manifest_input_condition:
            raise ValueError(
                f"Case {cid!r} run_log.json input_condition ({rlog['input_condition']!r}) "
                f"conflicts with manifest input_condition ({manifest_input_condition!r})"
            )
    rl_status = rlog.get("status")
    if not isinstance(rl_status, str) or rl_status not in {"completed", "failed"}:
        raise ValueError(f"Case {cid!r} run_log.json 'status' must be 'completed' or 'failed' (got {rl_status!r})")
    if rl_status != expected_status:
        raise ValueError(
            f"Case {cid!r} run_log.json status ({rl_status!r}) conflicts with manifest status ({expected_status!r})"
        )
    if expected_status == "failed":
        fr = rlog.get("failure_reason")
        if not isinstance(fr, str) or not fr.strip():
            raise ValueError(f"Case {cid!r} run_log.json failed case must include a non-empty 'failure_reason'")
        return None
    if "used_task_fields" in rlog:
        if rlog["used_task_fields"] is None:
            raise ValueError(f"Case {cid!r} run_log.json 'used_task_fields' cannot be null; omit the key or pass a list")
        return rlog["used_task_fields"]
    return None


def _manifest_entry_relpath(entry: dict[str, Any], key: str, default_rel: str, cid: str) -> str:
    if key not in entry or entry[key] is None:
        return default_rel
    val = entry[key]
    if not isinstance(val, str):
        raise ValueError(f"Manifest entry {cid!r} '{key}' must be a relative path string (got {val!r})")
    if not val:
        return default_rel
    return val


def _read_submission_cases(submission_path: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Discover cases from a website ``submission.zip``, unpacked folder, or generic JSON dir."""
    src = Path(submission_path).resolve()
    if not src.exists():
        raise FileNotFoundError(f"Submission path not found: {src.name}")
    # Support passing a HouseBench web saved submission folder (prefer atomic submission.zip over async payload/).
    if src.is_dir() and not (src / "manifest.json").is_file() and (src / "submission_meta.json").is_file():
        zip_cand = src / "submission.zip"
        payload_cand = src / "payload"
        if zip_cand.exists() or zip_cand.is_symlink():
            resolved_zip = zip_cand.resolve()
            if not resolved_zip.is_relative_to(src):
                raise ValueError("Symlink submission.zip escapes submission directory")
            if resolved_zip.is_file():
                src = resolved_zip
        elif payload_cand.exists() or payload_cand.is_symlink():
            resolved_payload = payload_cand.resolve()
            if not resolved_payload.is_relative_to(src):
                raise ValueError("Symlink payload/ escapes submission directory")
            manifest_cand = resolved_payload / "manifest.json"
            if manifest_cand.exists() or manifest_cand.is_symlink():
                resolved_manifest = manifest_cand.resolve()
                if not resolved_manifest.is_relative_to(src):
                    raise ValueError("Symlink payload/manifest.json escapes submission directory")
                if resolved_manifest.is_file():
                    src = resolved_payload
    source_meta = _source_metadata(src)

    if src.is_file() and src.suffix.lower() == ".zip":
        budget = _ZipBudget()
        with zipfile.ZipFile(src) as zf:
            member_map = budget.index_members(zf)
            visible_names = [n for n in sorted(member_map) if not n.startswith("__MACOSX/")]
            manifest_name = (
                "manifest.json"
                if "manifest.json" in member_map
                else next((n for n in visible_names if n.endswith("/manifest.json")), None)
            )
            if manifest_name is not None:
                prefix = manifest_name[: -len("manifest.json")]
                manifest = budget.read_json(zf, member_map[manifest_name])
                if not isinstance(manifest, dict) or not isinstance(manifest.get("cases"), list):
                    raise ValueError("manifest.json must be a JSON object with a 'cases' list")
                m_open_cat = manifest.get("opening_category")
                m_input_cond = manifest.get("input_condition")
                items: list[dict[str, Any]] = []
                seen_casefold: dict[str, str] = {}
                for entry in manifest["cases"]:
                    if not isinstance(entry, dict) or "case_id" not in entry:
                        raise ValueError("Each manifest case entry must be a JSON object with 'case_id'")
                    cid = _safe_case_id(entry["case_id"])
                    _check_unique_case_id(seen_casefold, cid)
                    has_design, entry_status = _parse_manifest_entry_status(entry, cid)
                    gen_rel = _manifest_entry_relpath(entry, "generated", f"cases/{cid}/generated.json", cid)
                    run_log_rel = _manifest_entry_relpath(entry, "run_log", f"cases/{cid}/run_log.json", cid)
                    gen_member = _resolve_zip_rel(prefix, gen_rel, field="manifest.generated")
                    run_log_member = _resolve_zip_rel(prefix, run_log_rel, field="manifest.run_log")

                    gen_doc = None
                    missing_declared = False
                    if has_design:
                        if gen_member in member_map:
                            gen_doc = _validate_manifest_generated(
                                budget.read_json(zf, member_map[gen_member]),
                                cid,
                                manifest_opening_category=m_open_cat,
                            )
                        else:
                            missing_declared = True
                    used_fields = None
                    run_log_required = bool(entry.get("run_log")) or (
                        m_input_cond in {"board1_graph_only", "board2_outline_only", "board3_outline_and_rooms"}
                    )
                    if run_log_member in member_map:
                        rlog = budget.read_json(zf, member_map[run_log_member])
                        used_fields = _validate_manifest_runlog(
                            rlog,
                            cid,
                            expected_status=entry_status,
                            manifest_input_condition=m_input_cond,
                        )
                    elif run_log_required:
                        raise ValueError(f"Case {cid!r} is missing required run_log file: {run_log_rel!r}")
                    items.append(
                        {
                            "case_id": cid,
                            "has_design": has_design,
                            "missing_declared_generated": missing_declared,
                            "generated": gen_doc,
                            "input_condition": m_input_cond,
                            "used_task_fields": used_fields,
                            "manifest_opening_category": m_open_cat,
                            "status": entry_status,
                        }
                    )
                meta = {
                    "model": manifest.get("model"),
                    "input_condition": m_input_cond,
                    "opening_category": m_open_cat,
                    **source_meta,
                }
                return meta, items

            # ZIP without manifest.json: match directory discovery rules (prefer generated.json files).
            items = []
            seen_casefold = {}
            ignored_names = {
                "manifest.json",
                "run_log.json",
                "summary.json",
                "task.json",
                "requirements.json",
                "gt.json",
                "reference.json",
                "ground_truth.json",
            }
            gen_members = [m for m in visible_names if m.split("/")[-1] == "generated.json"]
            selected_members = gen_members if gen_members else [
                m for m in visible_names if m.lower().endswith(".json") and m.split("/")[-1] not in ignored_names
            ]
            for member in selected_members:
                parts = member.split("/")
                inferred_cid = parts[-2] if (parts[-1] == "generated.json" and len(parts) >= 2) else Path(parts[-1]).stem
                gen_doc = budget.read_json(zf, member_map[member])
                if not isinstance(gen_doc, dict):
                    raise ValueError(f"Generated layout in {member!r} must be a JSON object")
                cid = _safe_case_id(str(gen_doc.get("case_id") or inferred_cid))
                _check_unique_case_id(seen_casefold, cid)
                if gen_doc.get("case_id") is None:
                    gen_doc = {**gen_doc, "case_id": cid}
                items.append({"case_id": cid, "has_design": True, "missing_declared_generated": False, "generated": gen_doc})
            return source_meta, items

    if src.is_dir():
        manifest_path = src / "manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(_safe_subpath(src, "manifest.json", field="manifest").read_text(encoding="utf-8-sig"))
            if not isinstance(manifest, dict) or not isinstance(manifest.get("cases"), list):
                raise ValueError("manifest.json must be a JSON object with a 'cases' list")
            m_open_cat = manifest.get("opening_category")
            m_input_cond = manifest.get("input_condition")
            items = []
            seen_casefold = {}
            for entry in manifest["cases"]:
                if not isinstance(entry, dict) or "case_id" not in entry:
                    raise ValueError("Each manifest case entry must be a JSON object with 'case_id'")
                cid = _safe_case_id(entry["case_id"])
                _check_unique_case_id(seen_casefold, cid)
                has_design, entry_status = _parse_manifest_entry_status(entry, cid)
                gen_rel = _manifest_entry_relpath(entry, "generated", f"cases/{cid}/generated.json", cid)
                run_log_rel = _manifest_entry_relpath(entry, "run_log", f"cases/{cid}/run_log.json", cid)
                gen_path = _safe_subpath(src, gen_rel, field="manifest.generated")
                run_log_path = _safe_subpath(src, run_log_rel, field="manifest.run_log")
                gen_doc = None
                missing_declared = False
                if has_design:
                    if gen_path.is_file():
                        gen_doc = _validate_manifest_generated(
                            json.loads(gen_path.read_text(encoding="utf-8-sig")),
                            cid,
                            manifest_opening_category=m_open_cat,
                        )
                    else:
                        missing_declared = True
                used_fields = None
                run_log_required = bool(entry.get("run_log")) or (
                    m_input_cond in {"board1_graph_only", "board2_outline_only", "board3_outline_and_rooms"}
                )
                if run_log_path.is_file():
                    rlog = json.loads(run_log_path.read_text(encoding="utf-8-sig"))
                    used_fields = _validate_manifest_runlog(
                        rlog,
                        cid,
                        expected_status=entry_status,
                        manifest_input_condition=m_input_cond,
                    )
                elif run_log_required:
                    raise ValueError(f"Case {cid!r} is missing required run_log file: {run_log_rel!r}")
                items.append(
                    {
                        "case_id": cid,
                        "has_design": has_design,
                        "missing_declared_generated": missing_declared,
                        "generated": gen_doc,
                        "input_condition": m_input_cond,
                        "used_task_fields": used_fields,
                        "manifest_opening_category": m_open_cat,
                        "status": entry_status,
                    }
                )
            meta = {
                "model": manifest.get("model"),
                "input_condition": m_input_cond,
                "opening_category": m_open_cat,
                **source_meta,
            }
            return meta, items

        # Generic directory without manifest.json (custom export folder).
        items = []
        seen_casefold = {}
        gen_files = sorted(src.rglob("generated.json"))
        if gen_files:
            for path in gen_files:
                resolved = path.resolve()
                if not resolved.is_relative_to(src):
                    raise ValueError(f"Symlink escapes submission directory: {path.name}")
                gen_doc = json.loads(resolved.read_text(encoding="utf-8-sig"))
                if not isinstance(gen_doc, dict):
                    raise ValueError(f"Generated layout in {path.name!r} must be a JSON object")
                cid = _safe_case_id(str(gen_doc.get("case_id") or path.parent.name))
                _check_unique_case_id(seen_casefold, cid)
                if gen_doc.get("case_id") is None:
                    gen_doc = {**gen_doc, "case_id": cid}
                items.append({"case_id": cid, "has_design": True, "missing_declared_generated": False, "generated": gen_doc})
        else:
            ignored_names = {
                "manifest.json",
                "summary.json",
                "run_log.json",
                "task.json",
                "requirements.json",
                "gt.json",
                "reference.json",
                "ground_truth.json",
            }
            for path in sorted(src.rglob("*.json")):
                if path.name in ignored_names:
                    continue
                resolved = path.resolve()
                if not resolved.is_relative_to(src):
                    raise ValueError(f"Symlink escapes submission directory: {path.name}")
                gen_doc = json.loads(resolved.read_text(encoding="utf-8-sig"))
                if not isinstance(gen_doc, dict):
                    raise ValueError(f"Generated layout in {path.name!r} must be a JSON object")
                cid = _safe_case_id(str(gen_doc.get("case_id") or path.stem))
                _check_unique_case_id(seen_casefold, cid)
                if gen_doc.get("case_id") is None:
                    gen_doc = {**gen_doc, "case_id": cid}
                items.append({"case_id": cid, "has_design": True, "missing_declared_generated": False, "generated": gen_doc})
        return source_meta, items

    raise ValueError(f"Unsupported submission input (expected a .zip archive or directory): {src.name}")


def _failed_case_summary(
    cid: str,
    case_out: Path,
    dims: tuple[str, ...],
    *,
    code: str,
    reason: str,
    error_type: str,
    has_task: bool,
    has_gt: bool,
    payload_subjective: bool = False,
) -> dict[str, Any]:
    dim_map = {
        d: {
            "dimension": d,
            "status": code,
            "score_0_1": None,
            "score_0_5": None,
            "metric_summary": {},
            "reason": reason,
            "error_type": error_type,
        }
        for d in dims
    }
    summary = {
        "schema": "plangrader_case_result/1.0",
        "case_id": cid,
        "evaluation_mode": "full" if payload_subjective else "objective_only",
        "status": "failed",
        "failed_dimensions": list(dims),
        "opening_category": None,
        "has_task": has_task,
        "has_gt": has_gt,
        "matching_id": None,
        "overall_0_1": None,
        "overall_0_5": None,
        "objective_overall_0_1": None,
        "objective_overall_0_5": None,
        "overall_dimensions_included": [],
        "reason": reason,
        "error_type": error_type,
        "dimensions": dim_map,
    }
    _write_json(case_out / "case_summary.json", summary)
    return summary


def _worker_eval_payload(payload: dict[str, Any]) -> dict[str, Any]:
    cid = payload["case_id"]
    case_out = Path(payload["output_dir"])
    dims = tuple(payload["dimensions"])
    if not payload["has_design"]:
        dim_map = {
            d: {
                "dimension": d,
                "status": "missing_generated",
                "score_0_1": None,
                "score_0_5": None,
                "metric_summary": {},
                "reason": "submission_marked_case_without_design",
            }
            for d in dims
        }
        summary = {
            "schema": "plangrader_case_result/1.0",
            "case_id": cid,
            "evaluation_mode": "full" if payload.get("subjective") else "objective_only",
            "status": "missing_generated",
            "failed_dimensions": [],
            "opening_category": None,
            "has_task": payload["task"] is not None,
            "has_gt": payload["gt"] is not None,
            "matching_id": None,
            "overall_0_1": None,
            "overall_0_5": None,
            "objective_overall_0_1": None,
            "objective_overall_0_5": None,
            "overall_dimensions_included": [],
            "dimensions": dim_map,
        }
        _write_json(case_out / "case_summary.json", summary)
        return summary

    sub_flag = bool(payload.get("subjective", False))
    if payload.get("missing_declared_generated"):
        return _failed_case_summary(
            cid,
            case_out,
            dims,
            code="missing_declared_generated_file",
            reason=f"Manifest declares has_design=true for case {cid!r}, but generated.json was not found.",
            error_type="FileNotFoundError",
            has_task=payload["task"] is not None,
            has_gt=payload["gt"] is not None,
            payload_subjective=sub_flag,
        )
    if payload.get("missing_required_task"):
        return _failed_case_summary(
            cid,
            case_out,
            dims,
            code="missing_task_brief",
            reason=f"Tasks archive/directory was provided, but no task brief was found for case {cid!r}.",
            error_type="FileNotFoundError",
            has_task=False,
            has_gt=payload["gt"] is not None,
            payload_subjective=sub_flag,
        )
    if payload.get("missing_required_gt"):
        return _failed_case_summary(
            cid,
            case_out,
            dims,
            code="missing_ground_truth",
            reason=f"Ground-truth archive/directory was provided, but no GT layout was found for case {cid!r}.",
            error_type="FileNotFoundError",
            has_task=payload["task"] is not None,
            has_gt=False,
            payload_subjective=sub_flag,
        )

    try:
        return evaluate_case(
            payload["generated"],
            task=payload["task"],
            gt=payload["gt"],
            output_dir=case_out,
            dimensions=dims,
            config=payload["config"],
            input_condition=payload.get("input_condition"),
            used_task_fields=payload.get("used_task_fields"),
            overwrite=False,
            manifest_opening_category=payload.get("manifest_opening_category"),
            subjective=sub_flag,
            judge=payload.get("judge"),
            subjective_policy=payload.get("subjective_policy"),
        )
    except Exception as exc:
        code = getattr(exc, "code", None) or "invalid_input"
        return _failed_case_summary(
            cid,
            case_out,
            dims,
            code=code,
            reason=_sanitize_error_text(str(exc), [case_out.parent.parent, case_out]),
            error_type=type(exc).__name__,
            has_task=payload["task"] is not None,
            has_gt=payload["gt"] is not None,
            payload_subjective=sub_flag,
        )


def evaluate_submission(
    submission_path: str | Path,
    *,
    tasks_path: str | Path | None = None,
    gt_path: str | Path | None = None,
    output_dir: str | Path,
    dimensions: tuple[str, ...] | list[str] = ALL_DIMENSIONS,
    config: dict[str, Any] | None = None,
    workers: int = 1,
    case_ids: list[str] | set[str] | None = None,
    overwrite: bool = False,
    subjective: bool = False,
    judge: Any = None,
    subjective_policy: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate an entire submission ZIP/directory across D1-D6 and write summary + CSV."""
    _configure_worker_env()

    dims = tuple(d for d in ALL_DIMENSIONS if d in dimensions)
    if not dims:
        raise ValueError(f"No valid dimensions requested; choose from {ALL_DIMENSIONS}")
    unknown_dims = set(dimensions) - set(ALL_DIMENSIONS)
    if unknown_dims:
        raise ValueError(f"Unknown dimensions: {sorted(unknown_dims)}")
    if workers < 1:
        raise ValueError("workers must be >= 1")

    worker_judge = judge
    if subjective and any(d in {"D3", "D4", "D5", "D6"} for d in dims):
        from subjective_evaluation.client import JudgeConfig, OpenAICompatibleJudge, _http_post_json, coerce_judge
        from subjective_evaluation.open_review import policy_config

        if subjective_policy is not None:
            policy_config(subjective_policy)
        runner = coerce_judge(judge)
        if isinstance(runner, OpenAICompatibleJudge):
            runner.validate_ready()
            if workers > 1:
                if runner._transport is not _http_post_json:
                    raise ValueError("Custom judge transport requires workers=1; pass JudgeConfig for multi-worker runs.")
                worker_judge = runner.config
        elif workers > 1 and not isinstance(judge, JudgeConfig):
            raise ValueError("Custom judge callables require workers=1; pass JudgeConfig for multi-worker batch evaluation.")

    protected = [Path(p) for p in (submission_path, tasks_path, gt_path) if p is not None]
    out_root = _validate_output_dir(output_dir, overwrite=overwrite, protected_inputs=protected)

    meta, raw_items = _read_submission_cases(Path(submission_path))
    if case_ids is not None:
        wanted = {_safe_case_id(c) for c in case_ids}
        available = {item["case_id"] for item in raw_items}
        missing_requested = sorted(wanted - available)
        if missing_requested:
            raise ValueError(f"Requested case_id(s) not found in submission: {missing_requested}")
        raw_items = [item for item in raw_items if item["case_id"] in wanted]
    if not raw_items:
        raise ValueError("Submission contains no cases to evaluate.")

    task_index = _JsonArchiveIndex(Path(tasks_path), preferred_filenames=("task.json", "requirements.json")) if tasks_path else None
    gt_index = (
        _JsonArchiveIndex(Path(gt_path), preferred_filenames=("gt.json", "reference.json", "ground_truth.json"))
        if (gt_path and "D1" in dims)
        else None
    )

    # Validate all case IDs and read task/GT inputs BEFORE touching or clearing output_dir.
    staged_items: list[dict[str, Any]] = []
    for item in raw_items:
        cid = _safe_case_id(item["case_id"])
        task_doc = task_index.read(cid) if task_index is not None else None
        gt_doc = gt_index.read(cid) if (gt_index is not None and "D1" in dims) else None
        staged_items.append(
            {
                "case_id": cid,
                "has_design": item["has_design"],
                "missing_declared_generated": bool(item.get("missing_declared_generated", False)),
                "missing_required_task": bool(item["has_design"] and task_index is not None and "D2" in dims and task_doc is None),
                "missing_required_gt": bool(item["has_design"] and gt_index is not None and "D1" in dims and gt_doc is None),
                "generated": item["generated"],
                "task": task_doc,
                "gt": gt_doc,
                "dimensions": dims,
                "config": config,
                "input_condition": item.get("input_condition"),
                "used_task_fields": item.get("used_task_fields"),
                "manifest_opening_category": item.get("manifest_opening_category"),
                "subjective": subjective,
                "judge": worker_judge,
                "subjective_policy": subjective_policy,
            }
        )

    _prepare_output_dir(out_root, overwrite=overwrite)
    cases_dir = out_root / "cases"
    cases_dir.mkdir(parents=True, exist_ok=True)
    cases_root = cases_dir.resolve()
    if cases_root.parent != out_root or not cases_root.is_relative_to(out_root):
        raise ValueError("Resolved cases output directory escapes output root.")

    payloads = []
    for staged in staged_items:
        cid = staged["case_id"]
        case_out = (cases_root / cid).resolve()
        if case_out.parent != cases_root or not case_out.is_relative_to(out_root):
            raise ValueError(f"Resolved output path escapes cases directory for case_id: {cid!r}")
        payloads.append({**staged, "output_dir": str(case_out)})

    case_results: list[dict[str, Any]] = []
    if workers == 1 or len(payloads) <= 1:
        for p in payloads:
            case_results.append(_worker_eval_payload(p))
    else:
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            futures = {pool.submit(_worker_eval_payload, p): p["case_id"] for p in payloads}
            for fut in as_completed(futures):
                case_results.append(fut.result())

    case_results.sort(key=lambda r: r["case_id"])

    completed_cases = sum(1 for r in case_results if r["status"] == "completed")
    partial_cases = sum(1 for r in case_results if r["status"] == "partial")
    failed_cases = sum(1 for r in case_results if r["status"] == "failed")
    missing_generated_cases = sum(1 for r in case_results if r["status"] == "missing_generated")

    # Aggregate statistics per dimension (both evaluated-case mean and zero-filled leaderboard mean).
    batch_open_cat = meta.get("opening_category")

    def _dim_applicable_when_all_missing(dim_name: str) -> bool:
        if dim_name in {"D3", "D4"}:
            return True
        if dim_name == "D1":
            return gt_path is not None
        if dim_name == "D2":
            return tasks_path is not None
        if dim_name == "D5":
            return batch_open_cat in {"doors", "doors_windows"}
        if dim_name == "D6":
            return batch_open_cat == "doors_windows"
        return False

    dim_agg: dict[str, Any] = {}
    for d in dims:
        statuses = Counter(r["dimensions"][d]["status"] for r in case_results if d in r["dimensions"])
        s01 = [
            r["dimensions"][d]["score_0_1"]
            for r in case_results
            if d in r["dimensions"]
            and r["dimensions"][d]["status"] == "complete"
            and r["dimensions"][d]["score_0_1"] is not None
        ]
        mean_01 = math.fsum(s01) / len(s01) if s01 else None
        zf_denom = len(s01) + statuses.get("missing_generated", 0)
        zf_applicable = bool(s01) or (statuses.get("missing_generated", 0) > 0 and _dim_applicable_when_all_missing(d))
        zf_mean_01 = (math.fsum(s01) / zf_denom) if (zf_applicable and zf_denom > 0 and partial_cases == 0 and failed_cases == 0) else None
        dim_agg[d] = {
            "completed_count": len(s01),
            "mean_score_0_1": round(mean_01, 6) if mean_01 is not None else None,
            "mean_score_0_5": round(5.0 * mean_01, 4) if mean_01 is not None else None,
            "zero_filled_mean_score_0_1": round(zf_mean_01, 6) if zf_mean_01 is not None else None,
            "zero_filled_mean_score_0_5": round(5.0 * zf_mean_01, 4) if zf_mean_01 is not None else None,
            "status_counts": dict(statuses),
        }

    if partial_cases == 0 and failed_cases == 0:
        batch_status = "completed"
        overall_vals = [
            r.get("overall_0_1", r.get("objective_overall_0_1"))
            for r in case_results
            if r["status"] == "completed" and r.get("overall_0_1", r.get("objective_overall_0_1")) is not None
        ]
        obj_overall_vals = [
            r["objective_overall_0_1"]
            for r in case_results
            if r["status"] == "completed" and r.get("objective_overall_0_1") is not None
        ]
        mean_overall_01 = math.fsum(overall_vals) / len(overall_vals) if overall_vals else None
        mean_obj_overall_01 = math.fsum(obj_overall_vals) / len(obj_overall_vals) if obj_overall_vals else None
        has_applicable_quality_dim = any(
            d in QUALITY_DIMENSIONS and _dim_applicable_when_all_missing(d) for d in dims
        )
        lb_overall_01 = (
            (math.fsum(overall_vals) / len(case_results))
            if (case_results and (overall_vals or (missing_generated_cases > 0 and has_applicable_quality_dim)))
            else None
        )
        lb_obj_overall_01 = (
            (math.fsum(obj_overall_vals) / len(case_results))
            if (case_results and (obj_overall_vals or (missing_generated_cases > 0 and has_applicable_quality_dim)))
            else None
        )
    else:
        batch_status = "partial" if (completed_cases > 0 or partial_cases > 0) else "failed"
        mean_overall_01 = None
        mean_obj_overall_01 = None
        lb_overall_01 = None
        lb_obj_overall_01 = None

    summary = {
        "schema": "plangrader_batch_summary/1.0",
        "evaluation_mode": "full" if subjective else "objective_only",
        "status": batch_status,
        "submission": meta,
        "dimensions": list(dims),
        "total_cases": len(case_results),
        "completed_cases": completed_cases,
        "partial_cases": partial_cases,
        "failed_cases": failed_cases,
        "missing_generated_cases": missing_generated_cases,
        "mean_overall_0_1": round(mean_overall_01, 6) if mean_overall_01 is not None else None,
        "mean_overall_0_5": round(5.0 * mean_overall_01, 4) if mean_overall_01 is not None else None,
        "leaderboard_mean_overall_0_1": round(lb_overall_01, 6) if lb_overall_01 is not None else None,
        "leaderboard_mean_overall_0_5": round(5.0 * lb_overall_01, 4) if lb_overall_01 is not None else None,
        "mean_objective_overall_0_1": round(mean_obj_overall_01, 6) if mean_obj_overall_01 is not None else None,
        "mean_objective_overall_0_5": round(5.0 * mean_obj_overall_01, 4) if mean_obj_overall_01 is not None else None,
        "leaderboard_mean_objective_overall_0_1": round(lb_obj_overall_01, 6) if lb_obj_overall_01 is not None else None,
        "leaderboard_mean_objective_overall_0_5": round(5.0 * lb_obj_overall_01, 4) if lb_obj_overall_01 is not None else None,
        "dimension_summary": dim_agg,
        "cases": case_results,
    }
    _write_json(out_root / "summary.json", summary)
    _write_scores_csv(out_root / "scores.csv", case_results, dims, subjective=subjective)
    return summary


def _csv_safe_cell(value: Any) -> str:
    text = "" if value is None else str(value)
    if text and text[0] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + text
    return text


def _write_scores_csv(
    path: Path,
    cases: list[dict[str, Any]],
    dims: tuple[str, ...],
    *,
    subjective: bool = False,
) -> None:
    fieldnames = ["case_id", "status", "opening_category"]
    for d in dims:
        fieldnames.extend([f"{d}_status", f"{d}_score_0_1", f"{d}_score_0_5"])
        if subjective and d in {"D3", "D4", "D5", "D6"}:
            fieldnames.extend([f"{d}_objective_0_1", f"{d}_subjective_0_1"])
    if subjective:
        fieldnames.extend(["overall_0_1", "overall_0_5"])
    fieldnames.extend(["objective_overall_0_1", "objective_overall_0_5"])

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for c in cases:
            row: dict[str, Any] = {
                "case_id": _csv_safe_cell(c["case_id"]),
                "status": _csv_safe_cell(c["status"]),
                "opening_category": _csv_safe_cell(c.get("opening_category") or ""),
                "objective_overall_0_1": "" if c.get("objective_overall_0_1") is None else f"{c['objective_overall_0_1']:.6f}",
                "objective_overall_0_5": "" if c.get("objective_overall_0_5") is None else f"{c['objective_overall_0_5']:.4f}",
            }
            if subjective:
                ov01 = c.get("overall_0_1")
                ov05 = c.get("overall_0_5")
                row["overall_0_1"] = "" if ov01 is None else f"{ov01:.6f}"
                row["overall_0_5"] = "" if ov05 is None else f"{ov05:.4f}"
            for d in dims:
                dr = c.get("dimensions", {}).get(d, {})
                row[f"{d}_status"] = _csv_safe_cell(dr.get("status", ""))
                row[f"{d}_score_0_1"] = "" if dr.get("score_0_1") is None else f"{dr['score_0_1']:.6f}"
                row[f"{d}_score_0_5"] = "" if dr.get("score_0_5") is None else f"{dr['score_0_5']:.4f}"
                if subjective and d in {"D3", "D4", "D5", "D6"}:
                    o01 = dr.get("objective_score_0_1")
                    s01 = dr.get("subjective_score_0_1")
                    row[f"{d}_objective_0_1"] = "" if o01 is None else f"{o01:.6f}"
                    row[f"{d}_subjective_0_1"] = "" if s01 is None else f"{s01:.6f}"
            writer.writerow(row)
