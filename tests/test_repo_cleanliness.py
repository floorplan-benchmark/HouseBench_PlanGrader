"""Static hygiene checks for the open-source PlanGrader repository."""
from __future__ import annotations

import ast
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {".py", ".json", ".md", ".toml", ".txt"}
EXTRA_TEXT_FILENAMES = {".gitignore", ".env.example"}
IGNORED_DIRS = {".git", "__pycache__", ".pytest_cache", "build", "dist", "eval_out"}

CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")
LOCAL_PATH_RE = re.compile(
    r"(?:(?<![A-Za-z0-9_])[A-Za-z]:\\[A-Za-z0-9_.-]+|(?<![A-Za-z0-9_])/(?:home|Users|mnt|root)/[A-Za-z0-9_.-]+)"
)
CREDENTIAL_RE = re.compile(
    r"(?:"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|"
    r"\bgh[pousr]_[A-Za-z0-9]{20,}\b|"
    r"\bAKIA[0-9A-Z]{16}\b|"
    r"\bsk-[A-Za-z0-9_-]{20,}\b|"
    r"\bAIza[0-9A-Za-z_-]{35}\b|"
    r"\b[A-Za-z0-9._%+-]+@(?:gmail|outlook|hotmail|qq|163|126|icloud|yahoo)\.[A-Za-z]{2,}\b"
    r")"
)
THIRD_PARTY_DATASET_RE = re.compile(r"\b(?:RPLAN|ResPlan|CubiCasa5k|CubiCasa)\b", re.IGNORECASE)

LOCAL_PACKAGES = frozenset(
    {
        "plangrader",
        "preprocessing",
        "subjective_evaluation",
        "D1_gt_fidelity",
        "D2_requirement_satisfaction",
        "D3_room_rationality",
        "D4_spatial_organization",
        "D5_circulation_accessibility",
        "D6_daylight_ventilation",
    }
)
ALLOWED_THIRD_PARTY = frozenset(
    {
        "affine",
        "matplotlib",
        "numpy",
        "ortools",
        "PIL",
        "pytest",
        "rasterio",
        "scipy",
        "shapely",
        "skimage",
    }
)


def _iter_repo_files():
    for path in sorted(REPO_ROOT.rglob("*")):
        if not path.is_file():
            continue
        if any(part in IGNORED_DIRS or part.endswith(".egg-info") for part in path.parts):
            continue
        if path.suffix.lower() in TEXT_SUFFIXES or path.name in EXTRA_TEXT_FILENAMES:
            yield path


def test_zero_cjk_characters():
    offenders = []
    for path in _iter_repo_files():
        text = path.read_text(encoding="utf-8")
        if CJK_RE.search(text):
            offenders.append(path.relative_to(REPO_ROOT).as_posix())
    assert not offenders, f"Found CJK characters in: {offenders}"


def test_no_hardcoded_local_paths():
    offenders = []
    for path in _iter_repo_files():
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".py":
            tree = ast.parse(text, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if LOCAL_PATH_RE.search(node.value):
                        offenders.append((path.relative_to(REPO_ROOT).as_posix(), node.lineno))
        else:
            for lineno, line in enumerate(text.splitlines(), start=1):
                if LOCAL_PATH_RE.search(line):
                    offenders.append((path.relative_to(REPO_ROOT).as_posix(), lineno))
    assert not offenders, f"Found hardcoded local filesystem paths: {offenders}"


def test_no_credentials_or_personal_emails():
    offenders = []
    for path in _iter_repo_files():
        if path.resolve() == Path(__file__).resolve():
            continue
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if CREDENTIAL_RE.search(line):
                offenders.append((path.relative_to(REPO_ROOT).as_posix(), lineno))
    assert not offenders, f"Found potential credentials or personal emails: {offenders}"


def test_no_third_party_dataset_names():
    offenders = []
    for path in _iter_repo_files():
        if path.resolve() == Path(__file__).resolve():
            continue
        text = path.read_text(encoding="utf-8")
        for lineno, line in enumerate(text.splitlines(), start=1):
            if THIRD_PARTY_DATASET_RE.search(line):
                offenders.append((path.relative_to(REPO_ROOT).as_posix(), lineno))
    assert not offenders, f"Found third-party dataset mentions: {offenders}"


def test_all_python_imports_are_self_contained():
    allowed = set(sys.stdlib_module_names) | LOCAL_PACKAGES | ALLOWED_THIRD_PARTY
    offenders = []
    for path in _iter_repo_files():
        if path.suffix.lower() != ".py":
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top not in allowed:
                        offenders.append((path.relative_to(REPO_ROOT).as_posix(), node.lineno, top))
            elif isinstance(node, ast.ImportFrom):
                if node.level and node.level > 0:
                    continue
                if node.module:
                    top = node.module.split(".", 1)[0]
                    if top not in allowed:
                        offenders.append((path.relative_to(REPO_ROOT).as_posix(), node.lineno, top))
    assert not offenders, f"Found undeclared or external imports: {offenders}"


def test_all_python_files_parse_cleanly():
    for path in _iter_repo_files():
        if path.suffix.lower() == ".py":
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
