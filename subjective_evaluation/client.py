"""Provider-agnostic OpenAI-compatible multimodal judge client (zero hardcoded keys, zero extra dependencies)."""
from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Any, Callable
import urllib.error
import urllib.parse
import urllib.request

from preprocessing.geometry_rules import EvaluationError, require
from preprocessing.storage import read, write_once

from .open_review import (
    build_chat_completions_payload,
    build_responses_payload,
    build_review_bundle,
    validate_bundle,
    validate_review,
    verify_artifacts,
    write_report,
)

DEFAULT_BASE_URL = "https://api.openai.com/v1"
DEFAULT_USER_AGENT = "HouseBench-PlanGrader/1.0"
SUPPORTED_API_STYLES = ("chat_completions", "responses")
SUPPORTED_RESPONSE_FORMATS = ("json_schema", "json_object", "none")

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL | re.IGNORECASE)
_THINK_BLOCK_RE = re.compile(r"<think\b[^>]*>.*?</think>", re.DOTALL | re.IGNORECASE)
_INLINE_COMMENT_RE = re.compile(r"\s+#.*$")
_SECRET_PATTERNS = (
    re.compile(r"Bearer\s+\S+", re.IGNORECASE),
    re.compile(r"\bsk-[A-Za-z0-9._-]{8,}"),
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9]{16,}"),
)


def _scrub_secrets(text: str, secret: str | None = None) -> str:
    out = str(text)
    if secret and len(secret) >= 4:
        out = out.replace(secret, "[redacted]")
    for idx, pat in enumerate(_SECRET_PATTERNS):
        out = pat.sub("Bearer [redacted]" if idx == 0 else "[redacted]", out)
    return out


def load_dotenv_file(path: str | Path) -> dict[str, str]:
    """Parse a simple KEY=VALUE .env file without mutating os.environ."""
    env_path = Path(path)
    if not env_path.is_file():
        raise FileNotFoundError(f"Env file not found: {env_path.name}")
    values: dict[str, str] = {}
    for raw_line in env_path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if val and val[0] in {"'", '"'}:
            quote = val[0]
            end = val.find(quote, 1)
            val = val[1:end] if end != -1 else val[1:]
        else:
            val = _INLINE_COMMENT_RE.sub("", val).strip()
        if key:
            values[key] = val
    return values


def _is_loopback_url(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host in {"localhost", "127.0.0.1", "::1"}


def _is_review_candidate(obj: dict[str, Any]) -> bool:
    return "status" in obj and "issues" in obj


def _extract_json_object(text: str) -> dict[str, Any]:
    """Parse a JSON object from model output, tolerating <think> blocks, prose, or Markdown fences."""
    cleaned = _THINK_BLOCK_RE.sub("", text).strip()
    if not cleaned:
        raise EvaluationError("Judge model returned empty text instead of JSON", code="evaluation_error")

    # 1. Direct JSON object.
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    # 2. Fenced ```json ... ``` blocks (prefer review-shaped dict, else last valid dict).
    fenced_dicts: list[dict[str, Any]] = []
    for match in _JSON_FENCE_RE.finditer(cleaned):
        try:
            parsed = json.loads(match.group(1))
            if isinstance(parsed, dict):
                fenced_dicts.append(parsed)
        except json.JSONDecodeError:
            continue
    for item in reversed(fenced_dicts):
        if _is_review_candidate(item):
            return item
    if fenced_dicts:
        return fenced_dicts[-1]

    # 3. Robust scan using JSONDecoder.raw_decode over every '{' offset.
    decoder = json.JSONDecoder()
    candidates: list[dict[str, Any]] = []
    pos = 0
    while True:
        idx = cleaned.find("{", pos)
        if idx == -1:
            break
        try:
            obj, end = decoder.raw_decode(cleaned, idx)
            if isinstance(obj, dict):
                candidates.append(obj)
                pos = end
                continue
        except json.JSONDecodeError:
            pass
        pos = idx + 1

    for item in reversed(candidates):
        if _is_review_candidate(item):
            return item
    if candidates:
        return candidates[-1]
    raise EvaluationError("Judge model output is not a valid JSON object", code="evaluation_error")


def _extract_chat_text(response_obj: dict[str, Any]) -> str:
    choices = response_obj.get("choices")
    if not isinstance(choices, list) or not choices:
        raise EvaluationError("Chat completions response contains no choices", code="evaluation_error")
    msg = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(msg, dict):
        raise EvaluationError("Chat completions choice is missing 'message'", code="evaluation_error")
    if msg.get("refusal"):
        raise EvaluationError(f"Judge model refused evaluation: {msg['refusal']}", code="evaluation_error")
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            item.get("text", "")
            for item in content
            if isinstance(item, dict) and item.get("type") in {"text", "output_text"} and isinstance(item.get("text"), str)
        ]
        return "\n".join(parts)
    raise EvaluationError("Chat completions message has no text content", code="evaluation_error")


def _extract_responses_text(response_obj: dict[str, Any]) -> str:
    status = response_obj.get("status")
    if status is not None and status != "completed":
        raise EvaluationError(
            f"Responses API status is {status!r} (expected 'completed'); raw response saved without auto-retry",
            code="evaluation_error",
        )
    if isinstance(response_obj.get("output_text"), str) and response_obj["output_text"].strip():
        return response_obj["output_text"]
    output = response_obj.get("output")
    if isinstance(output, list):
        parts: list[str] = []
        for item in output:
            if not isinstance(item, dict):
                continue
            for block in item.get("content", []) if isinstance(item.get("content"), list) else []:
                if not isinstance(block, dict):
                    continue
                if block.get("type") == "refusal" and block.get("refusal"):
                    raise EvaluationError(f"Judge model refused evaluation: {block['refusal']}", code="evaluation_error")
                if block.get("type") in {"output_text", "text"} and isinstance(block.get("text"), str):
                    parts.append(block["text"])
        if parts:
            return "\n".join(parts)
    raise EvaluationError("Responses API payload contains no output text", code="evaluation_error")


@dataclass
class JudgeConfig:
    """Configuration for calling any OpenAI-compatible multimodal LLM judge.

    Credentials are never hardcoded or serialized. By default, ``api_key`` is resolved from:
      1. Explicit ``api_key`` argument (Python API only)
      2. ``api_key_env`` environment variable (if set)
      3. ``PLANGRADER_API_KEY`` or ``OPENAI_API_KEY`` environment variable
      4. Optional ``env_file`` (if explicitly provided)
    """

    model: str | None = None
    api_key: str | None = field(default=None, repr=False)
    base_url: str | None = None
    api_style: str = "chat_completions"
    response_format: str = "json_schema"
    api_key_env: str | None = None
    env_file: str | Path | None = None
    reasoning_effort: str | None = None
    temperature: float | None = None
    timeout_seconds: float | None = None
    extra_headers: dict[str, str] = field(default_factory=dict)

    def resolve(self) -> dict[str, Any]:
        """Resolve effective model, base URL, and API key without mutating the config object."""
        file_env: dict[str, str] = {}
        if self.env_file is not None:
            file_env = load_dotenv_file(self.env_file)

        def _get_env(name: str) -> str | None:
            val = os.environ.get(name)
            if val is not None and val.strip():
                return val.strip()
            fval = file_env.get(name)
            if fval is not None and fval.strip():
                return fval.strip()
            return None

        api_style = (self.api_style or "chat_completions").strip().lower()
        require(
            api_style in SUPPORTED_API_STYLES,
            f"Unsupported api_style {self.api_style!r}; expected one of {SUPPORTED_API_STYLES}",
        )

        response_format = (self.response_format or "json_schema").strip().lower()
        require(
            response_format in SUPPORTED_RESPONSE_FORMATS,
            f"Unsupported response_format {self.response_format!r}; expected one of {SUPPORTED_RESPONSE_FORMATS}",
        )

        model = (self.model or _get_env("PLANGRADER_MODEL") or _get_env("OPENAI_MODEL") or "").strip()
        require(
            bool(model),
            "Subjective review requires a judge model name. Pass --judge-model MODEL or set PLANGRADER_MODEL / OPENAI_MODEL.",
        )

        base_url = (
            self.base_url
            or _get_env("PLANGRADER_BASE_URL")
            or _get_env("OPENAI_BASE_URL")
            or DEFAULT_BASE_URL
        ).strip().rstrip("/")
        parsed = urllib.parse.urlparse(base_url)
        require(parsed.scheme in {"http", "https"} and bool(parsed.netloc), f"Invalid judge base_url: {base_url!r}")

        api_key = self.api_key.strip() if isinstance(self.api_key, str) and self.api_key.strip() else None
        key_source = "explicit"
        if api_key is None:
            if self.api_key_env:
                api_key = _get_env(self.api_key_env)
                key_source = f"env:{self.api_key_env}"
            else:
                api_key = _get_env("PLANGRADER_API_KEY") or _get_env("OPENAI_API_KEY")
                key_source = "env:PLANGRADER_API_KEY|OPENAI_API_KEY"

        if not api_key and not _is_loopback_url(base_url):
            hint_var = self.api_key_env or "OPENAI_API_KEY"
            raise EvaluationError(
                f"Missing API key for subjective review ({key_source}). "
                f"Set {hint_var} (or PLANGRADER_API_KEY) in your environment or pass --env-file.",
                code="invalid_input",
            )

        if self.reasoning_effort is not None:
            require(
                self.reasoning_effort in {"low", "medium", "high"},
                f"Invalid reasoning_effort {self.reasoning_effort!r}; expected 'low', 'medium', or 'high'",
            )
        if self.temperature is not None:
            require(
                isinstance(self.temperature, (int, float)) and not isinstance(self.temperature, bool) and 0.0 <= self.temperature <= 2.0,
                "temperature must be between 0.0 and 2.0",
            )
        if self.timeout_seconds is not None:
            require(
                isinstance(self.timeout_seconds, (int, float)) and not isinstance(self.timeout_seconds, bool) and self.timeout_seconds > 0,
                "timeout_seconds must be a positive number",
            )

        return {
            "model": model,
            "api_key": api_key,
            "base_url": base_url,
            "api_style": api_style,
            "response_format": response_format,
            "reasoning_effort": self.reasoning_effort,
            "temperature": self.temperature,
            "timeout_seconds": self.timeout_seconds,
            "extra_headers": dict(self.extra_headers),
        }


def _http_post_json(url: str, payload: dict[str, Any], headers: dict[str, str], timeout: float) -> dict[str, Any]:
    auth = headers.get("Authorization", "")
    secret = auth.split(" ", 1)[1].strip() if auth.lower().startswith("bearer ") and " " in auth else None
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw_bytes = resp.read()
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read(4096).decode("utf-8", errors="replace").strip()
        except Exception:
            detail = ""
        detail = _scrub_secrets(detail, secret)
        raise EvaluationError(
            f"Judge API HTTP {exc.code}: {detail[:400] or exc.reason}",
            code="evaluation_error",
        ) from exc
    except urllib.error.URLError as exc:
        raise EvaluationError(
            f"Judge API connection failed: {_scrub_secrets(str(exc.reason), secret)}",
            code="evaluation_error",
        ) from exc
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except Exception as exc:
        raise EvaluationError(f"Judge API returned non-JSON body: {exc}", code="evaluation_error") from exc
    if not isinstance(parsed, dict):
        raise EvaluationError("Judge API response body must be a JSON object", code="evaluation_error")
    return parsed


class OpenAICompatibleJudge:
    """Single-pass MLLM judge calling any OpenAI-compatible multimodal endpoint."""

    def __init__(
        self,
        config: JudgeConfig | None = None,
        *,
        transport: Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]] | None = None,
    ) -> None:
        self.config = config or JudgeConfig()
        self._transport = transport or _http_post_json

    def validate_ready(self) -> dict[str, Any]:
        """Validate credentials and endpoint configuration eagerly before running cases."""
        return self.config.resolve()

    def judge_bundle(self, bundle_path: str | Path, output_dir: str | Path) -> dict[str, Any]:
        """Call the configured judge on a prepared bundle.json and write auditable artifacts."""
        bpath = Path(bundle_path).resolve()
        bundle = read(bpath)
        return self.judge_prepared(bundle, bpath.parent, output_dir)

    def judge_prepared(self, bundle: dict[str, Any], bundle_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
        validate_bundle(bundle)
        require(bundle["status"] == "ready", "Dimension is inapplicable or gated; no judge call required", code="evaluation_skipped")
        out_dir = Path(output_dir).resolve()
        require(not out_dir.is_relative_to(Path(__file__).resolve().parent), "Judge outputs must be outside the source directory")
        require(not out_dir.exists() or not any(out_dir.iterdir()), "Judge output directory must be new or empty")

        resolved = self.config.resolve()
        verify_artifacts(bundle, bundle_dir)

        timeout = float(resolved["timeout_seconds"] or bundle["policy"].get("timeout_seconds", 600))
        if resolved["api_style"] == "responses":
            endpoint = f"{resolved['base_url']}/responses"
            payload = build_responses_payload(
                bundle,
                bundle_dir,
                resolved["model"],
                temperature=resolved["temperature"],
                reasoning_effort=resolved["reasoning_effort"],
            )
        else:
            endpoint = f"{resolved['base_url']}/chat/completions"
            payload = build_chat_completions_payload(
                bundle,
                bundle_dir,
                resolved["model"],
                temperature=resolved["temperature"],
                reasoning_effort=resolved["reasoning_effort"],
                response_format=resolved["response_format"],
            )

        headers = {
            "Content-Type": "application/json",
            "User-Agent": DEFAULT_USER_AGENT,
            **resolved["extra_headers"],
        }
        if resolved["api_key"]:
            headers["Authorization"] = f"Bearer {resolved['api_key']}"

        response_obj = self._transport(endpoint, payload, headers, timeout)
        write_once(out_dir / "raw_response.json", response_obj)

        text = (
            _extract_responses_text(response_obj)
            if resolved["api_style"] == "responses"
            else _extract_chat_text(response_obj)
        )
        raw_review = _extract_json_object(text)
        write_once(out_dir / "review.json", raw_review)

        reviewer_meta = {
            "type": "openai_api" if resolved["api_style"] == "responses" else "openai_compatible_api",
            "name": str(response_obj.get("model") or resolved["model"]),
            "requested_model": resolved["model"],
            "api_style": resolved["api_style"],
            "response_format": resolved["response_format"] if resolved["api_style"] == "chat_completions" else "json_schema",
            "response_id": response_obj.get("id"),
            "parameters": {
                "max_retries": 0,
                "temperature": resolved["temperature"],
                "reasoning_effort": resolved["reasoning_effort"],
                "timeout_seconds": timeout,
            },
        }
        validated = validate_review(bundle, raw_review, reviewer_meta)
        write_once(out_dir / "validated.json", validated)
        write_report(validated, out_dir / "report.html")
        return validated

    def __call__(self, bundle: dict[str, Any], bundle_dir: Path, output_dir: Path) -> dict[str, Any]:
        return self.judge_prepared(bundle, bundle_dir, output_dir)


def coerce_judge(judge: JudgeConfig | OpenAICompatibleJudge | Callable | None) -> OpenAICompatibleJudge | Callable:
    """Normalize a JudgeConfig, OpenAICompatibleJudge, or custom Python callable."""
    if judge is None:
        return OpenAICompatibleJudge(JudgeConfig())
    if isinstance(judge, JudgeConfig):
        return OpenAICompatibleJudge(judge)
    if isinstance(judge, OpenAICompatibleJudge):
        return judge
    if callable(judge):
        return judge
    raise TypeError("judge must be a JudgeConfig, OpenAICompatibleJudge, or callable(bundle, bundle_dir) -> dict")


def review_dimension(
    packet: dict[str, Any],
    objective: dict[str, Any] | None,
    dimension: str,
    output_dir: str | Path,
    *,
    judge: JudgeConfig | OpenAICompatibleJudge | Callable | None = None,
    policy: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Prepare a blind bundle for D3-D6 and, if ready, execute and validate the subjective judge."""
    out_root = Path(output_dir).resolve()
    bundle = build_review_bundle(packet, objective, dimension, out_root, policy=policy)
    if bundle["status"] != "ready":
        return bundle, None

    runner = coerce_judge(judge)
    judged_dir = out_root / "judged"
    if isinstance(runner, OpenAICompatibleJudge):
        validated = runner.judge_prepared(bundle, out_root, judged_dir)
    else:
        raw_or_validated = runner(bundle, out_root)
        require(isinstance(raw_or_validated, dict), "Custom judge callable must return a review dict")
        if raw_or_validated.get("schema") == "validated_open_review/1.0":
            validated = raw_or_validated
            if not (judged_dir / "validated.json").exists():
                write_once(judged_dir / "validated.json", validated)
                write_report(validated, judged_dir / "report.html")
        else:
            write_once(judged_dir / "review.json", raw_or_validated)
            reviewer_name = getattr(runner, "__name__", None) or type(runner).__name__
            validated = validate_review(bundle, raw_or_validated, {"type": "custom_judge", "name": str(reviewer_name)})
            write_once(judged_dir / "validated.json", validated)
            write_report(validated, judged_dir / "report.html")
    return bundle, validated
