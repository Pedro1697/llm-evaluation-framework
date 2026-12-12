import pytest
from datetime import datetime, timezone
from copy import deepcopy
from llm_evaluator.regression.regression_engine import compare_runs
from llm_evaluator.storage.run_models import EvaluationRun
from llm_evaluator.evaluation.evaluation_models import EvaluationResult
from llm_evaluator.metrics.metrics_models import EvaluationMetrics
from llm_evaluator.regression.regression_models import RunComparison, CaseComparison


baseline_results = [
    EvaluationResult(
        test_id="Ex_1",
        passed=True,
        reason=None,
        evaluation_type="deterministic"
    ),
    EvaluationResult(
            test_id="Ex_2",
            passed=False,
            reason=None,
            evaluation_type="deterministic"
    ),
    EvaluationResult(
            test_id="Ex_3",
            passed=True,
            reason=None,
            evaluation_type="deterministic"
    ),
    EvaluationResult(
            test_id="Ex_4",
            passed=False,
            reason=None,
            evaluation_type="deterministic"
    ),
        
]

candidate_results = [
    EvaluationResult(
        test_id="Ex_1",
        passed=False,
        reason=None,
        evaluation_type="deterministic"
    ),
    EvaluationResult(
            test_id="Ex_2",
            passed=True,
            reason=None,
            evaluation_type="deterministic"
    ),
    EvaluationResult(
            test_id="Ex_3",
            passed=True,
            reason=None,
            evaluation_type="deterministic"
    ),
    EvaluationResult(
            test_id="Ex_4",
            passed=False,
            reason=None,
            evaluation_type="deterministic"
    ),
        
]

baseline_metrics = EvaluationMetrics(
    total_cases=4,
    passed_cases=2,
    failed_cases=2,
    pass_rate=0.5
)
candidate_metrics = EvaluationMetrics(
    total_cases=4,
    passed_cases=2,
    failed_cases=2,
    pass_rate=0.5
)

candidate_results_2 = [
    EvaluationResult(
        test_id="Ex_1",
        passed=True,
        reason=None,
        evaluation_type="deterministic"
    ),
    EvaluationResult(
            test_id="Ex_2",
            passed=True,
            reason=None,
            evaluation_type="deterministic"
    ),
    EvaluationResult(
            test_id="Ex_3",
            passed=True,
            reason=None,
            evaluation_type="deterministic"
    ),
    EvaluationResult(
            test_id="Ex_4",
            passed=False,
            reason=None,
            evaluation_type="deterministic"
    ),
        
]

candidate_metrics_2 = EvaluationMetrics(
    total_cases=4,
    passed_cases=3,
    failed_cases=1,
    pass_rate=0.75
)

candidate_results_3 = [
    EvaluationResult(
        test_id="Ex_1",
        passed=False,
        reason=None,
        evaluation_type="deterministic"
    ),
    EvaluationResult(
            test_id="Ex_2",
            passed=False,
            reason=None,
            evaluation_type="deterministic"
    ),
    EvaluationResult(
            test_id="Ex_3",
            passed=True,
            reason=None,
            evaluation_type="deterministic"
    ),
    EvaluationResult(
            test_id="Ex_4",
            passed=False,
            reason=None,
            evaluation_type="deterministic"
    ),
        
]
candidate_metrics_3 = EvaluationMetrics(
    total_cases=4,
    passed_cases=1,
    failed_cases=3,
    pass_rate=0.25
)

expected_comparisons = [
    CaseComparison(
        test_id="Ex_1",
        baseline_passed=True,
        candidate_passed=False,
        status="regression"
    ),
    CaseComparison(
        test_id="Ex_2",
        baseline_passed=False,
        candidate_passed=True,
        status="improvement"
    ),
    CaseComparison(
        test_id="Ex_3",
        baseline_passed=True,
        candidate_passed=True,
        status="unchanged_passed"
    ),
    CaseComparison(
        test_id="Ex_4",
        baseline_passed=False,
        candidate_passed=False,
        status="unchanged_failed"
    )
]

baseline_run_data = {
    "run_id":"run_001",
    "timestamp": datetime.now(timezone.utc),
    "model_name":"model_v1",
    "judge_model_name":"judge_v1",
    "prompt_version" :"v1",
    "dataset_version" :"v1",
    "results": baseline_results,
    "metrics": baseline_metrics
}

candidate_run_data = {
    "run_id":"run_002",
    "timestamp": datetime.now(timezone.utc),
    "model_name":"model_v2",
    "judge_model_name":"judge_v1",
    "prompt_version" :"v2",
    "dataset_version" :"v1",
    "results": candidate_results,
    "metrics": candidate_metrics
}

def test_valid_run_comparison():
    baseline_run = EvaluationRun(**baseline_run_data)
    candidate_run = EvaluationRun(**candidate_run_data)

    run_comparison = compare_runs(baseline=baseline_run,candidate=candidate_run)

    assert isinstance(run_comparison,RunComparison)
    assert run_comparison.baseline_run_id == "run_001"
    assert run_comparison.candidate_run_id == "run_002"
    assert run_comparison.total_cases == 4
    assert run_comparison.regressions == 1
    assert run_comparison.improvements == 1
    assert run_comparison.unchanged_passed == 1
    assert run_comparison.unchanged_failed == 1
    assert run_comparison.baseline_pass_rate == 0.5
    assert run_comparison.candidate_pass_rate == 0.5
    assert run_comparison.pass_rate_delta == 0.0
    assert run_comparison.comparisons == expected_comparisons

def test_different_results_order():
    copy_candidate_run_data = candidate_run_data.copy()
    reverse_candidate_results = candidate_results[::-1]
    copy_candidate_run_data["results"] = reverse_candidate_results
    baseline_run = EvaluationRun(**baseline_run_data)
    
    candidate_run = EvaluationRun(**copy_candidate_run_data)
    run_comparison = compare_runs(baseline=baseline_run,candidate=candidate_run)
    
    assert isinstance(run_comparison,RunComparison)
    assert run_comparison.baseline_run_id == "run_001"
    assert run_comparison.candidate_run_id == "run_002"
    assert run_comparison.total_cases == 4
    assert run_comparison.regressions == 1
    assert run_comparison.improvements == 1
    assert run_comparison.unchanged_passed == 1
    assert run_comparison.unchanged_failed == 1
    assert run_comparison.baseline_pass_rate == 0.5
    assert run_comparison.candidate_pass_rate == 0.5
    assert run_comparison.pass_rate_delta == 0.0
    assert run_comparison.comparisons == expected_comparisons


def test_positive_pass_rate_delta():
    copy_candidate_run_data = candidate_run_data.copy()
    copy_candidate_run_data["results"] = candidate_results_2
    copy_candidate_run_data["metrics"] = candidate_metrics_2

    baseline_run = EvaluationRun(**baseline_run_data)
    candidate_run = EvaluationRun(**copy_candidate_run_data)
    run_comparison = compare_runs(baseline=baseline_run,candidate=candidate_run)
    
    assert isinstance(run_comparison,RunComparison)
    assert run_comparison.baseline_run_id == "run_001"
    assert run_comparison.candidate_run_id == "run_002"
    assert run_comparison.total_cases == 4
    assert run_comparison.regressions == 0
    assert run_comparison.improvements == 1
    assert run_comparison.unchanged_passed == 2
    assert run_comparison.unchanged_failed == 1
    assert run_comparison.baseline_pass_rate == 0.5
    assert run_comparison.candidate_pass_rate == 0.75
    assert run_comparison.pass_rate_delta == 0.25
    #assert run_comparison.comparisons == expected_comparisons

def test_negative_pass_rate_delta():
    copy_candidate_run_data = candidate_run_data.copy()
    copy_candidate_run_data["results"] = candidate_results_3
    copy_candidate_run_data["metrics"] = candidate_metrics_3

    baseline_run = EvaluationRun(**baseline_run_data)
    candidate_run = EvaluationRun(**copy_candidate_run_data)
    run_comparison = compare_runs(baseline=baseline_run,candidate=candidate_run)
    
    assert isinstance(run_comparison,RunComparison)
    assert run_comparison.baseline_run_id == "run_001"
    assert run_comparison.candidate_run_id == "run_002"
    assert run_comparison.total_cases == 4
    assert run_comparison.regressions == 1
    assert run_comparison.improvements == 0
    assert run_comparison.unchanged_passed == 1
    assert run_comparison.unchanged_failed == 2
    assert run_comparison.baseline_pass_rate == 0.5
    assert run_comparison.candidate_pass_rate == 0.25
    assert run_comparison.pass_rate_delta == -0.25
    #assert run_comparison.comparisons == expected_comparisons

def test_identical_results():
    copy_candidate_run_data = candidate_run_data.copy()
    copy_candidate_run_data["results"] = baseline_results.copy()
    baseline_run = EvaluationRun(**baseline_run_data)
    candidate_run = EvaluationRun(**copy_candidate_run_data)
    run_comparison = compare_runs(baseline=baseline_run,candidate=candidate_run)
    assert isinstance(run_comparison,RunComparison)
    assert run_comparison.baseline_run_id == "run_001"
    assert run_comparison.candidate_run_id == "run_002"
    assert run_comparison.total_cases == 4
    assert run_comparison.regressions == 0
    assert run_comparison.improvements == 0
    assert run_comparison.unchanged_passed == 2
    assert run_comparison.unchanged_failed == 2
    assert run_comparison.baseline_pass_rate == 0.5
    assert run_comparison.candidate_pass_rate == 0.5
    assert run_comparison.pass_rate_delta == 0.0
    #assert run_comparison.comparisons == expected_comparisons
    

def test_different_dataset_version():
    copy_candidate_run_data = candidate_run_data.copy()
    copy_candidate_run_data["dataset_version"] = "v2"
    baseline_run = EvaluationRun(**baseline_run_data)
    candidate_run = EvaluationRun(**copy_candidate_run_data)
    with pytest.raises(ValueError,match="The dataset version must be equal to have a precise comparison"):
        compare_runs(baseline=baseline_run,candidate=candidate_run)

def test_different_judge_models():
    copy_candidate_run_data = candidate_run_data.copy()
    copy_candidate_run_data["judge_model_name"] = "judge_v2"
    baseline_run = EvaluationRun(**baseline_run_data)
    candidate_run = EvaluationRun(**copy_candidate_run_data)
    with pytest.raises(ValueError,match="The judge model must be the same to have a precise comparison"):
        compare_runs(baseline=baseline_run,candidate=candidate_run)

def test_different_test_ids():
    copy_candidate_run_data = deepcopy(candidate_run_data)
    copy_candidate_run_data["results"][0].test_id = "different_id"

    baseline_run = EvaluationRun(**baseline_run_data)
    candidate_run = EvaluationRun(**copy_candidate_run_data)
    with pytest.raises(ValueError,match="The runs do not contain the same tests"):
            compare_runs(baseline=baseline_run,candidate=candidate_run)

def test_different_evaluation_types():
    copy_candidate_run_data = deepcopy(candidate_run_data)
    copy_candidate_run_data["results"][0].evaluation_type = "llm_judge"
    baseline_run = EvaluationRun(**baseline_run_data)
    candidate_run = EvaluationRun(**copy_candidate_run_data)
    with pytest.raises(ValueError,match="the evaluation type from the models differ"):
        compare_runs(baseline=baseline_run,candidate=candidate_run)

def test_empty_runs():
    copy_baseline_run_data = deepcopy(baseline_run_data)
    copy_candidate_run_data = deepcopy(candidate_run_data)

    empty_metrics = EvaluationMetrics(
        total_cases=0,
        passed_cases=0,
        failed_cases=0,
        pass_rate=0.0
    )

    copy_baseline_run_data["results"] = []
    copy_candidate_run_data["results"] = []

    copy_baseline_run_data["metrics"] = empty_metrics.model_copy()
    copy_candidate_run_data["metrics"] = empty_metrics.model_copy()

    baseline_run = EvaluationRun(**copy_baseline_run_data)
    candidate_run = EvaluationRun(**copy_candidate_run_data)

    run_comparison = compare_runs(
        baseline=baseline_run,
        candidate=candidate_run
    )