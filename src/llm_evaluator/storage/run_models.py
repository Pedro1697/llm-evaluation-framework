from pydantic import BaseModel, Field, model_validator
from datetime import datetime
from uuid import uuid4
from ..evaluation.evaluation_models import EvaluationResult
from ..metrics.metrics_models import EvaluationMetrics

class EvaluationRun(BaseModel):
    run_id: str = Field(
    default_factory=lambda: str(uuid4()),
    min_length=1,
    pattern=r"^[A-Za-z0-9_-]+$")
    langsmith_trace_id: str | None = Field(default=None,min_length=1)
    timestamp: datetime
    model_name: str = Field(min_length=1)
    judge_model_name: str = Field(min_length=1)
    prompt_version: str = Field(min_length=1)
    dataset_version: str = Field(min_length=1)
    results: list[EvaluationResult]
    metrics: EvaluationMetrics

    @model_validator(mode="after")
    def validate_run(self):
        passed_results = 0
        failed_results = 0
        seen_ids: set[str] = set()
        for result in self.results:
            if result.test_id in seen_ids:
                raise ValueError(f"Duplicate test ID: {result.test_id}")
            seen_ids.add(result.test_id)
            if result.passed:
                passed_results += 1
            else:
                failed_results += 1

        if len(self.results) != self.metrics.total_cases:
            raise ValueError("The number of total cases with the number of the results not match")
        elif passed_results != self.metrics.passed_cases:
            raise ValueError("The number of passed cases between the metrics and the evaluation results not match")
        elif failed_results != self.metrics.failed_cases:
            raise ValueError("The number of failed cases between the metrics and the evaluation results not match")

        return self
    

