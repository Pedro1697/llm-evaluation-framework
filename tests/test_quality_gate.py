import pytest

from llm_evaluator.config import QualityGateConfig
from llm_evaluator.regression.quality_gate import evaluate_quality_gate
from llm_evaluator.regression.regression_models import (
    RunComparison,
    CaseComparison
)


def create_comparison(
    regressions: int = 0,
    improvements: int = 0,
    unchanged_passed: int = 0,
    unchanged_failed: int = 0
) -> RunComparison:

    comparisons: list[CaseComparison] = []

    configurations = [
        (regressions, True, False, "regression"),
        (improvements, False, True, "improvement"),
        (unchanged_passed, True, True, "unchanged_passed"),
        (unchanged_failed, False, False, "unchanged_failed")
    ]

    for count, baseline, candidate, status in configurations:
        for _ in range(count):
            comparisons.append(
                CaseComparison(
                    test_id=f"test_{len(comparisons) + 1}",
                    baseline_passed=baseline,
                    candidate_passed=candidate,
                    status=status
                )
            )

    total_cases = len(comparisons)

    baseline_pass_rate = (
        (regressions + unchanged_passed) / total_cases
        if total_cases else 0.0
    )

    candidate_pass_rate = (
        (improvements + unchanged_passed) / total_cases
        if total_cases else 0.0
    )

    return RunComparison(
        baseline_run_id="baseline",
        candidate_run_id="candidate",
        total_cases=total_cases,
        regressions=regressions,
        improvements=improvements,
        unchanged_passed=unchanged_passed,
        unchanged_failed=unchanged_failed,
        baseline_pass_rate=baseline_pass_rate,
        candidate_pass_rate=candidate_pass_rate,
        pass_rate_delta=candidate_pass_rate - baseline_pass_rate,
        comparisons=comparisons
    )

def test_quality_gate_passed():
    comparison = create_comparison(
        unchanged_passed=9,
        unchanged_failed=1
    )

    config = QualityGateConfig()

    result = evaluate_quality_gate(comparison, config)

    assert result.passed is True
    assert result.violations == []

def test_minimum_pass_rate_violation():
    comparison = create_comparison(
        unchanged_passed=7,
        unchanged_failed=3
    )

    config = QualityGateConfig()

    result = evaluate_quality_gate(comparison, config)

    assert result.passed is False
    assert len(result.violations) == 1

def test_maximum_regressions_violation():
    comparison = create_comparison(
        regressions=1,
        improvements=1,
        unchanged_passed=8
    )

    config = QualityGateConfig()

    result = evaluate_quality_gate(comparison, config)

    assert result.passed is False
    assert len(result.violations) == 1

def test_maximum_pass_rate_drop_violation():
    comparison = create_comparison(
        regressions=1,
        unchanged_passed=9
    )

    config = QualityGateConfig(
        max_regressions=1
    )

    result = evaluate_quality_gate(comparison, config)

    assert result.passed is False
    assert len(result.violations) == 1

def test_minimum_pass_rate_boundary():
    comparison = create_comparison(
        unchanged_passed=8,
        unchanged_failed=2
    )

    config = QualityGateConfig(
        min_pass_rate=0.80
    )

    result = evaluate_quality_gate(comparison, config)

    assert result.passed is True
    assert result.violations == []

def test_maximum_regressions_boundary():
    comparison = create_comparison(
        regressions=2,
        improvements=2,
        unchanged_passed=16
    )

    config = QualityGateConfig(
        max_regressions=2
    )

    result = evaluate_quality_gate(comparison, config)

    assert result.passed is True
    assert result.violations == []

def test_maximum_pass_rate_drop_boundary():
    comparison = create_comparison(
        regressions=1,
        unchanged_passed=17,
        unchanged_failed=2
    )

    config = QualityGateConfig(
        max_pass_rate_drop=0.05,
        max_regressions=1
    )

    result = evaluate_quality_gate(comparison, config)

    assert result.passed is True
    assert result.violations == []

def test_maximum_pass_rate_drop_boundary():
    comparison = create_comparison(
        regressions=1,
        unchanged_passed=17,
        unchanged_failed=2
    )

    config = QualityGateConfig(
        max_pass_rate_drop=0.05,
        max_regressions=1
    )

    result = evaluate_quality_gate(comparison, config)

    assert result.passed is True
    assert result.violations == []


def test_multiple_quality_gate_violations():
    comparison = create_comparison(
        regressions=3,
        unchanged_passed=6,
        unchanged_failed=1
    )

    config = QualityGateConfig()

    result = evaluate_quality_gate(comparison, config)

    assert result.passed is False
    assert len(result.violations) == 3

def test_empty_comparison():
    comparison = create_comparison()

    config = QualityGateConfig(
        min_pass_rate=0.0,
        max_pass_rate_drop=1.0,
        max_regressions=0
    )

    result = evaluate_quality_gate(comparison, config)

    assert result.passed is False
    assert len(result.violations) == 1

def test_custom_quality_gate_config():
    comparison = create_comparison(
        regressions=2,
        unchanged_passed=7,
        unchanged_failed=1
    )

    config = QualityGateConfig(
        min_pass_rate=0.60,
        max_pass_rate_drop=0.25,
        max_regressions=3
    )

    result = evaluate_quality_gate(comparison, config)

    assert result.passed is True
    assert result.violations == []