from ..dataset.models import GoldenTestCase
from .evaluation_models import EvaluationResult
from .deterministic_evaluator import evaluate_deterministic
from langsmith import traceable, get_current_run_tree
from collections.abc import Callable
from .judge_models import JudgeResult

@traceable(name="evaluate_test_case",run_type="chain")
def evaluate_test_case(
        test_case: GoldenTestCase,
        actual:str,
        judge:Callable[[GoldenTestCase,str],JudgeResult]
) -> EvaluationResult:
    tree = get_current_run_tree()
    if tree is not None:
        tree.add_metadata({
            "test_id":test_case.id,
            "category":test_case.category,
            "evaluation_type":test_case.evaluation_type
        })
    if test_case.evaluation_type == "deterministic":
        result = evaluate_deterministic(test_case.expected_answer,actual,test_case.validation_rule)
        return EvaluationResult(
            test_id=test_case.id,
            evaluation_type=test_case.evaluation_type,
            passed=result,
            reason=None
        )
    elif test_case.evaluation_type == "llm_judge":
        result = judge(test_case,actual)
        return EvaluationResult(
            test_id=test_case.id,
            evaluation_type=test_case.evaluation_type,
            passed=result.passed,
            reason=result.reason
        )
    raise ValueError(f"Unsupported evaluation tyepe: {test_case.evaluation_type}")
