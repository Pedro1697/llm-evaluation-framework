import pytest
from pydantic import ValidationError
from llm_evaluator.regression.quality_gate_models import QualityGateResult


@pytest.mark.parametrize(
    "passed, violations",
    [
        (True, []),
        (False, ["Maximum pass rate drop exceeded."])
    ]
)
def test_valid_quality_gate_result(passed, violations):
    result = QualityGateResult(
        passed=passed,
        violations=violations
    )

    assert result.passed is passed
    assert result.violations == violations


@pytest.mark.parametrize(
    "passed, violations, error_message",
    [
        (
            True,
            ["Maximum pass rate drop exceeded."],
            "The quality gate cannot pass and it has violations"
        ),
        (
            False,
            [],
            "The quality gate cannot be reject and it does not have violations"
        )
    ]
)
def test_invalid_quality_gate_result(
    passed,
    violations,
    error_message
):
    with pytest.raises(ValidationError, match=error_message):
        QualityGateResult(
            passed=passed,
            violations=violations
        )