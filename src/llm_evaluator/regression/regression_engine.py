from collections import Counter
from ..storage.run_models import EvaluationRun
from .regression_models import RunComparison, CaseComparison
from ..evaluation.evaluation_models import EvaluationResult


def compare_runs(
        baseline: EvaluationRun,
        candidate: EvaluationRun
) -> RunComparison:
    if baseline.dataset_version != candidate.dataset_version:
        raise ValueError(
            "The dataset version must be equal to have a precise comparison"
        )
    if baseline.judge_model_name !=  candidate.judge_model_name:
        raise ValueError(
            "The judge model must be the same to have a precise comparison"
        )

    if len(baseline.results) != len(candidate.results):
        raise ValueError(
            "The size of the results between runs differs, they have to be of the same size"
        )
    baseline_set: set[str] = set()
    candidate_set: set[str] = set()

    for result in baseline.results:
        baseline_set.add(result.test_id)

    for result in candidate.results:
        candidate_set.add(result.test_id)

    if baseline_set != candidate_set:
        raise ValueError(
            f"The runs do not contain the same tests in the baseline results appear {baseline_set-candidate_set} in the candidate results appear {candidate_set-baseline_set}"
        )

    baseline_results: dict[str,EvaluationResult] = {}
    candidate_results: dict[str,EvaluationResult] = {}

    for result in baseline.results:
        baseline_results[result.test_id] = result

    for result in candidate.results:
        candidate_results[result.test_id] = result

    comparisons: list[CaseComparison] = []

    for test_id, baseline_result in baseline_results.items():
        candidate_result = candidate_results[test_id]


        if baseline_result.evaluation_type != candidate_result.evaluation_type:
            raise ValueError(
                f"The test with the id {test_id} the evaluation type from the models differ. In the baseline {baseline_result.evaluation_type} and {candidate_result.evaluation_type}"
            )

        if baseline_result.passed  and candidate_result.passed:
            status = "unchanged_passed"
        elif baseline_result.passed and not candidate_result.passed:
            status = "regression"
        elif not baseline_result.passed and candidate_result.passed:
            status = "improvement"
        else:
            status = "unchanged_failed"

        comparisons.append(
            CaseComparison(
                test_id=test_id,
                baseline_passed=baseline_result.passed,
                candidate_passed=candidate_result.passed,
                status=status
            )
        )

    counts = Counter(case.status for case in comparisons)
    total_cases = len(comparisons)
    baseline_pass_rate = baseline.metrics.pass_rate
    candidate_pass_rate = candidate.metrics.pass_rate
    pass_rate_delta = candidate_pass_rate - baseline_pass_rate

    run_comparison = RunComparison(
        baseline_run_id=baseline.run_id,
        candidate_run_id=candidate.run_id,
        total_cases=total_cases,
        regressions=counts["regression"],
        improvements=counts["improvement"],
        unchanged_passed=counts["unchanged_passed"],
        unchanged_failed=counts["unchanged_failed"],
        baseline_pass_rate=baseline_pass_rate,
        candidate_pass_rate=candidate_pass_rate,
        pass_rate_delta=pass_rate_delta,
        comparisons=comparisons

    )
    return run_comparison