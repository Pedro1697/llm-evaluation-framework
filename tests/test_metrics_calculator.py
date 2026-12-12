from llm_evaluator.metrics.metrics_calculator import calculate_metrics
from llm_evaluator.evaluation.evaluation_models import EvaluationResult
from llm_evaluator.metrics.metrics_models import EvaluationMetrics
from copy import deepcopy
import pytest


metric_dataset = [
    EvaluationResult(
        test_id="test_1",
        evaluation_type="deterministic",
        passed=True,
        reason=None
    ),
    EvaluationResult(
            test_id="test_2",
            evaluation_type="deterministic",
            passed=True,
            reason=None
        ),
    EvaluationResult(
            test_id="test_3",
            evaluation_type="deterministic",
            passed=True,
            reason=None
            ),
    EvaluationResult(
            test_id="test_4",
            evaluation_type="deterministic",
            passed=False,
            reason=None
                )
]

metric_dataset_failed = [
    EvaluationResult(
        test_id="test_1",
        evaluation_type="deterministic",
        passed=False,
        reason=None
    ),
    EvaluationResult(
            test_id="test_2",
            evaluation_type="deterministic",
            passed=False,
            reason=None
        )]

def test_calculate_metrics_mixed_results():
    expected_results = EvaluationMetrics(
        total_cases=4,
        passed_cases=3,
        failed_cases=1,
        pass_rate=0.75
    )
    results = calculate_metrics(metric_dataset)

    assert expected_results.total_cases == results.total_cases
    assert expected_results.passed_cases == results.passed_cases
    assert expected_results.failed_cases == results.failed_cases
    assert expected_results.pass_rate == results.pass_rate
    assert isinstance(results,EvaluationMetrics)

def test_calculate_metrics_all_passed():
    all_passed_dataset = deepcopy(metric_dataset)
    all_passed_dataset[-1].passed = True
    expected_results = EvaluationMetrics(
        total_cases=4,
        passed_cases=4,
        failed_cases=0,
        pass_rate=1
    )
    results = calculate_metrics(all_passed_dataset)
    assert expected_results.total_cases == results.total_cases
    assert expected_results.passed_cases == results.passed_cases
    assert expected_results.failed_cases == results.failed_cases
    assert expected_results.pass_rate == results.pass_rate
    assert isinstance(results,EvaluationMetrics)


def test_calculate_metrics_all_failed():
    expected_results = EvaluationMetrics(
        total_cases=2,
        passed_cases=0,
        failed_cases=2,
        pass_rate=0.0
    )
    results = calculate_metrics(metric_dataset_failed)
    assert expected_results.total_cases == results.total_cases
    assert expected_results.passed_cases == results.passed_cases
    assert expected_results.failed_cases == results.failed_cases
    assert expected_results.pass_rate == results.pass_rate
    assert isinstance(results,EvaluationMetrics)
    

def test_calculate_metrics_empty_results(caplog: pytest.LogCaptureFixture):
    empty_dataset: list[EvaluationResult] = []
    expected_results = EvaluationMetrics(
        total_cases = 0,
        passed_cases=0,
        failed_cases=0,
        pass_rate=0.0
    )
    results = calculate_metrics(empty_dataset)
    assert "No test cases were evaluated" in caplog.text
    assert expected_results.total_cases == results.total_cases
    assert expected_results.passed_cases == results.passed_cases
    assert expected_results.failed_cases == results.failed_cases
    assert expected_results.pass_rate == results.pass_rate
    assert isinstance(results,EvaluationMetrics)