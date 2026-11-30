"""Optimized Correlation Dimension (D2) engine, diagnostics, and plotting."""

from chaos_llm.d2.engine import (
    analyze_distance_matrix,
    analyze_point_cloud,
    chunked_pooled_correlation_curve,
    correlation_curves_from_distance,
    fit_correlation_dimension,
    levina_bickel_mle,
    loop_screen,
    make_synthetic_attractor,
    pairwise_distance,
    twonn_estimator,
    typical_scale,
)

__all__ = [
    "analyze_distance_matrix",
    "analyze_point_cloud",
    "chunked_pooled_correlation_curve",
    "correlation_curves_from_distance",
    "fit_correlation_dimension",
    "levina_bickel_mle",
    "loop_screen",
    "make_synthetic_attractor",
    "pairwise_distance",
    "twonn_estimator",
    "typical_scale",
]
