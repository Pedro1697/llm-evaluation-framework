import pytest
from pydantic import ValidationError
from llm_evaluator.metrics.metrics_models import EvaluationMetrics



def test_valid_metrics():
    metrics = EvaluationMetrics(
        total_cases=10,
        passed_cases=7,
        failed_cases=3,
        pass_rate=0.7
    )
    assert isinstance(metrics,EvaluationMetrics)
    assert metrics.total_cases == 10
    assert metrics.passed_cases == 7
    assert metrics.failed_cases == 3
    assert metrics.pass_rate == 0.7

@pytest.mark.parametrize(
        "total_cases,passed_cases,failed_cases,pass_rate",
        [
            (-10,7,3,0.7),
            (10,-7,3,0.7),
            (10,7,-3,0.7)
        ]
)
def test_negative_case_counts(
        total_cases,passed_cases,failed_cases,pass_rate
):
    with pytest.raises(ValidationError):
        EvaluationMetrics(
            total_cases=total_cases,
            passed_cases=passed_cases,
            failed_cases=failed_cases,
            pass_rate=pass_rate)

@pytest.mark.parametrize(
        "pass_rate",
        [
            (-0.1),
            (1.1)
        ]
)
def test_invalid_pass_rate(pass_rate):
    with pytest.raises(ValidationError):
        EvaluationMetrics(
            total_cases=10,
            passed_cases=7,
            failed_cases=3,
            pass_rate=pass_rate
        )

def test_inconsistent_case_counts():
    with pytest.raises(ValidationError, match="The cases tested are different from the total cases in the dataset"):
        EvaluationMetrics(
        total_cases=10,
        passed_cases=7,
        failed_cases=5,
        pass_rate=0.7)

def test_inconsistent_pass_rate():
    with pytest.raises(ValidationError, match="The percentage between the pass rate and the passed cases/total cases do not match"):
            EvaluationMetrics(
            total_cases=10,
            passed_cases=7,
            failed_cases=3,
            pass_rate=0.81)

def test_empty_metrics():
    metrics = EvaluationMetrics(
        total_cases=0,
        passed_cases=0,
        failed_cases=0,
        pass_rate=0.0
    )
    assert isinstance(metrics,EvaluationMetrics)
    assert metrics.total_cases == 0
    assert metrics.passed_cases == 0
    assert metrics.failed_cases == 0
    assert metrics.pass_rate == 0.0

def test_invalid_pass_rate_empty_metrics():
    with pytest.raises(ValidationError, match="The pass rate cannot be different from 0.0 because we do not have any case to evaluate"):
            EvaluationMetrics(
            total_cases=0,
            passed_cases=0,
            failed_cases=0,
            pass_rate=0.81)