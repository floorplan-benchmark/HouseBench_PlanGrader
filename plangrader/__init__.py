"""HouseBench PlanGrader: Multi-dimensional objective and MLLM-as-a-judge evaluation for generated floor plans."""
from __future__ import annotations

from subjective_evaluation import JudgeConfig, OpenAICompatibleJudge, review_dimension, summarize_with_subjective

from .adapter import adapt_case_inputs, normalize_room_type, to_similarity_type
from .objective_summary import summarize_objective
from .runner import ALL_DIMENSIONS, DEFAULT_CONFIG, QUALITY_DIMENSIONS, evaluate_case, evaluate_submission

__version__ = "1.0.0"

__all__ = [
    "ALL_DIMENSIONS",
    "DEFAULT_CONFIG",
    "JudgeConfig",
    "OpenAICompatibleJudge",
    "QUALITY_DIMENSIONS",
    "__version__",
    "adapt_case_inputs",
    "evaluate_case",
    "evaluate_submission",
    "normalize_room_type",
    "review_dimension",
    "summarize_objective",
    "summarize_with_subjective",
    "to_similarity_type",
]
