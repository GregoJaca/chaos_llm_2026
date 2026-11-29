"""Fast, vectorized Recurrence Plot (RP) and RQA toolkit for Chaos-LLM."""

from chaos_llm.rp.metrics import (
    compare_rps,
    compute_rqa,
    detect_loop_onset,
    make_surrogate,
    pairwise_distance,
    select_threshold,
    threshold_matrix,
)

__all__ = [
    "compare_rps",
    "compute_rqa",
    "detect_loop_onset",
    "make_surrogate",
    "pairwise_distance",
    "select_threshold",
    "threshold_matrix",
]
