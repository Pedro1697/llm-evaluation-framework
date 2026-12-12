from ..dataset.models import GoldenTestCase
from .evaluation_models import EvaluationResult
from .evaluation_router import evaluate_test_case
from langsmith import traceable
from collections.abc import Callable
from .judge_models import JudgeResult

@traceable(name="evaluate_dataset",run_type="chain")
def evaluate_dataset(
        test_cases: list[GoldenTestCase],
        actual_answers: dict[str,str],
        judge:Callable[[GoldenTestCase,str],str]
) -> list[EvaluationResult]:
    evaluation_results_list: list[EvaluationResult] = []
    missing_ids = []
    for test_case in test_cases:
        if test_case.id not in actual_answers:
            missing_ids.append(test_case.id)
    if missing_ids:
        raise ValueError(f"Missing Answers for test cases: {missing_ids}")
    for test_case in test_cases:
        actual = actual_answers[test_case.id]
        result = evaluate_test_case(test_case,actual,judge)
        evaluation_results_list.append(result)
    return evaluation_results_list