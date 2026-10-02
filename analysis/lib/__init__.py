"""analysis.lib —— 全项目唯一的指标与统计口径实现。

每个函数在 docstring 中回引 docs\\07 的小节号；任何修改必须先改文档再改代码。
"""

from .probs import to_probs, aggregate_members, rank_score, predictive_entropy, mutual_information
from .calibration import ece, mce, nll, brier, reliability_curve, build_bins
from .selective import (
    risk_coverage_curve, selective_risk, queue_error_curve, aurc, random_aurc,
    risk_at_coverage, queue_error_at_coverage, coverage_for_accuracy,
    auto_accuracy, system_accuracy, recovery_ratio,
)
from .ood import auroc, fpr_at_tpr
from .stats import paired_bootstrap

__all__ = [
    "to_probs", "aggregate_members", "rank_score", "predictive_entropy", "mutual_information",
    "ece", "mce", "nll", "brier", "reliability_curve", "build_bins",
    "risk_coverage_curve", "selective_risk", "queue_error_curve",
    "aurc", "random_aurc", "risk_at_coverage", "queue_error_at_coverage", "coverage_for_accuracy",
    "auto_accuracy", "system_accuracy", "recovery_ratio",
    "auroc", "fpr_at_tpr",
    "paired_bootstrap",
]
