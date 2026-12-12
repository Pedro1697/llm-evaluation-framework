import pytest
import json
from pathlib import Path
from datetime import datetime, timezone
from pydantic import ValidationError
from llm_evaluator.storage.run_models import EvaluationRun
from llm_evaluator.storage.run_storage import load_run, save_run
from llm_evaluator.evaluation.evaluation_models import EvaluationResult
from llm_evaluator.metrics.metrics_models import EvaluationMetrics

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

@pytest.fixture
def valid_run() -> EvaluationRun:
    valid_run = EvaluationRun(
        timestamp= datetime.now(timezone.utc),
        model_name= "claude-haiku-5-5",
        judge_model_name= "claude-haiku-5-5",
        prompt_version= "v1",
        dataset_version= "v1",
        results=list_evaluation_results,
        metrics= metrics
    )

    return valid_run

def test_save_run(valid_run:EvaluationRun,tmp_path:Path):
    expected_filename = f"{valid_run.timestamp.strftime('%Y-%m-%d_%H-%M-%S_%f')}.json"
    file_path = save_run(run=valid_run,output_dir=tmp_path)
    assert isinstance(file_path,Path)
    assert file_path.is_file()
    assert file_path.suffix == ".json"
    assert file_path.name == expected_filename

def test_save_run_missing_directories(
        valid_run: EvaluationRun,
        tmp_path: Path
):
    output_dir = tmp_path/"evaluations"/"runs"
    assert not output_dir.exists()

    file_path = save_run(run=valid_run,output_dir=output_dir)
    assert file_path.exists()
    assert output_dir.is_dir()
    assert file_path.is_file()
    assert file_path.parent == output_dir

def test_save_run_duplicate_filename(
        valid_run: EvaluationRun,
        tmp_path: Path
):
    file_path = save_run(run=valid_run,output_dir=tmp_path)
    assert file_path.exists()
    with pytest.raises(FileExistsError):
        save_run(run=valid_run,output_dir=tmp_path)

def test_load_run(valid_run:EvaluationRun,tmp_path:Path):
    file_path = tmp_path/"test_run.json"
    json_data = valid_run.model_dump_json(indent=2)
    file_path.write_text(json_data,encoding="utf-8")
    loaded_run = load_run(file_name=file_path)

    assert isinstance(loaded_run,EvaluationRun)
    assert loaded_run == valid_run

def test_load_run_missing_file(tmp_path: Path):
    path = tmp_path/"norun.json"
    assert not path.exists()
    with pytest.raises(FileNotFoundError):
        load_run(file_name=path)

def test_load_run_malformed_json(tmp_path: Path):
    path = tmp_path/"malformed.json"
    invalid_json = '{"run_id:'
    path.write_text(invalid_json,encoding="utf-8")
    with pytest.raises(ValidationError):
        load_run(file_name=path)

def test_load_run_invalid_data(valid_run:EvaluationRun,tmp_path:Path):
    path = tmp_path/"invalid_run.json"
    valid_run_dict = valid_run.model_dump(mode="json")
    valid_run_dict["model_name"] = ""
    json_valid_run = json.dumps(valid_run_dict)
    path.write_text(json_valid_run,encoding="utf-8")
    with pytest.raises(ValidationError):
        load_run(file_name=path)

def test_save_load_round_trip(
        valid_run: EvaluationRun,
        tmp_path: Path
):
    file_path =  save_run(valid_run,output_dir=tmp_path)
    load_json = load_run(file_name=file_path)
    assert isinstance(load_json,EvaluationRun)
    assert load_json == valid_run