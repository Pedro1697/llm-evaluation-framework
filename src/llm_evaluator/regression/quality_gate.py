from ..config import QualityGateConfig
from .quality_gate_models import QualityGateResult
from .regression_models import RunComparison
from math import isclose


def evaluate_quality_gate(
        comparison: RunComparison,
        config: QualityGateConfig
) -> QualityGateResult:

    violations: list[str] = []

    if len(comparison.comparisons) == 0:
        violations.append("The quality gate failed bacause we cannot evaluaty empty runs")
    if config.min_pass_rate > comparison.candidate_pass_rate:
        violations.append(
            f"Candidate pass rate {comparison.candidate_pass_rate:.2%} "
            f"is below the minimum required {config.min_pass_rate:.2%}"
            )   
    if config.max_regressions < comparison.regressions:
        violations.append(
            f"Candidate has {comparison.regressions} regressions, "
            f"exceeding the maximum allowed {config.max_regressions}"
            )
    if comparison.pass_rate_delta < -config.max_pass_rate_drop and not isclose(
        comparison.pass_rate_delta,
        -config.max_pass_rate_drop,
        rel_tol=0.0,
        abs_tol=1e-9
        ):
        violations.append(
            f"Pass rate drop {-comparison.pass_rate_delta:.2%} "
            f"exceeds the maximum allowed {config.max_pass_rate_drop:.2%}"
            )
    return QualityGateResult(
        passed=not violations,
        violations=violations
        )