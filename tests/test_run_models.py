import pytest
from datetime import datetime,timezone
from pydantic import ValidationError
from llm_evaluator.storage.run_models import EvaluationRun
from llm_evaluator.evaluation.evaluation_models import EvaluationResult
from llm_evaluator.metrics.metrics_models import EvaluationMetrics
from uuid import UUID


list_evaluation_results = [
    EvaluationResult(
        test_id="Ex_1",
        evaluation_type="deterministic",
        passed=True,
        reason=None
    ),
    EvaluationResult(
            test_id="Ex_2",
            evaluation_type="deterministic",
            passed=False,
            reason=None
        )
]

metrics = EvaluationMetrics(
    total_cases=2,
    passed_cases=1,
    failed_cases=1,
    pass_rate=0.5
)


valid_run_data = {
    "run_id": "run_001",
    "timestamp": datetime.now(timezone.utc),
    "model_name": "claude-haiku-5-5",
    "judge_model_name" :"claude-haiku-5-5",
    "prompt_version" :"v1",
    "dataset_version" :"v1",
    "results": list_evaluation_results,
    "metrics": metrics
}



def test_valid_evaluation_run():
    run = EvaluationRun(**valid_run_data)
    assert isinstance(run,EvaluationRun)
    assert run.run_id == valid_run_data["run_id"]
    assert run.timestamp == valid_run_data["timestamp"]
    assert run.model_name == valid_run_data["model_name"]
    assert run.judge_model_name == valid_run_data["judge_model_name"]
    assert run.prompt_version == valid_run_data["prompt_version"]
    assert run.dataset_version == valid_run_data["dataset_version"]

    assert run.results == list_evaluation_results
    assert run.metrics == metrics

def test_inconsistent_total_cases():
    new_metrics = EvaluationMetrics(
    total_cases=4,
    passed_cases=2,
    failed_cases=2,
    pass_rate=0.5
    )
    invalid_run_data = valid_run_data.copy()
    invalid_run_data["metrics"] = new_metrics
    with pytest.raises(ValidationError,match="The number of total cases with the number of the results not match"):
        EvaluationRun(**invalid_run_data)

def test_inconsistent_passed_cases():
    new_metrics = EvaluationMetrics(
        total_cases=2,
        passed_cases=2,
        failed_cases=0,
        pass_rate=1.0
        )
    invalid_run_data = valid_run_data.copy()
    invalid_run_data["metrics"] = new_metrics
    with pytest.raises(ValidationError,match="The number of passed cases between the metrics and the evaluation results not match"):
        EvaluationRun(**invalid_run_data)

def test_duplicate_test_ids():
    new_list_evaluation_results = [
    EvaluationResult(
        test_id="Ex_1",
        evaluation_type="deterministic",
        passed=True,
        reason=None
    ),
    EvaluationResult(
            test_id="Ex_1",
            evaluation_type="deterministic",
            passed=False,
            reason=None
        )]
    invalid_run_data = valid_run_data.copy()
    invalid_run_data["results"] = new_list_evaluation_results
    with pytest.raises(ValidationError,match="Duplicate test ID: Ex_1"):
            EvaluationRun(**invalid_run_data)

def test_empty_evaluation_run():
    new_metrics = EvaluationMetrics(
        total_cases= 0,
        passed_cases= 0,
        failed_cases= 0,
        pass_rate= 0.0
    )
    new_valid_run_data_empty = valid_run_data.copy()
    new_valid_run_data_empty["results"] = []
    new_valid_run_data_empty["metrics"] = new_metrics
    run = EvaluationRun(**new_valid_run_data_empty)

    assert isinstance(run,EvaluationRun)
    assert run.results == new_valid_run_data_empty["results"]
    assert run.metrics == new_valid_run_data_empty["metrics"]

@pytest.mark.parametrize(
        "field_name",
        [
        ("run_id"),
        ("model_name"),
        ("judge_model_name"),
        ("prompt_version"),
        ("dataset_version")
])
def test_empty_fields(field_name):
    invalid_run_data = valid_run_data.copy()
    invalid_run_data[field_name] = ""
    with pytest.raises(ValidationError):
        EvaluationRun(**invalid_run_data)

def test_automatic_run_id():
    valid_data = valid_run_data.copy()
    valid_data.pop("run_id")
    run = EvaluationRun(**valid_data)
    assert isinstance(run.run_id,str)
    generated_uuid = UUID(run.run_id)
    assert generated_uuid.version == 4

def test_unique_run_ids():
    valid_run = valid_run_data.copy()
    valid_run.pop("run_id")
    run1 = EvaluationRun(**valid_run)
    run2 = EvaluationRun(**valid_run)
    assert run1.run_id != run2.run_id