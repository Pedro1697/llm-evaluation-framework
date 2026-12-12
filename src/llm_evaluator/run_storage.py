from pathlib import Path
from .run_models import EvaluationRun

def save_run(run:EvaluationRun,output_dir: Path) -> Path:
    formatted_timestamp = run.timestamp.strftime("%Y-%m-%d_%H-%M-%S_%f")
    output_dir.mkdir(mode=0o777,parents=True,exist_ok=True)
    file_path = output_dir/f"{formatted_timestamp}.json"
    json_data = run.model_dump_json(indent=2)

    with file_path.open(mode="x",encoding="utf-8") as file:
        file.write(json_data)

    return file_path

def load_run(file_name: Path) -> EvaluationRun:
    json_data = file_name.read_text(encoding="utf-8",errors="strict")
    json_to_validationrun = EvaluationRun.model_validate_json(json_data)

    return json_to_validationrun