from ..evaluation.evaluation_models import EvaluationResult
from .metrics_models import EvaluationMetrics
import logging

logger = logging.getLogger(__name__)

def calculate_metrics(
        results: list[EvaluationResult]
) -> EvaluationMetrics:
    total_cases = len(results)
    passed_cases = 0
    failed_cases = 0

    for result in results:
        if result.passed:
            passed_cases +=1
        else:
            failed_cases += 1

    if total_cases !=0:
        pass_rate = passed_cases/total_cases
    else:
        pass_rate = 0.0
        logger.warning("No test cases were evaluated. Passs rate equal to 0.0")

    return EvaluationMetrics(
        total_cases=total_cases,
        passed_cases=passed_cases,
        failed_cases = failed_cases,
        pass_rate=pass_rate)
