from ..regression.regression_models import RunComparison

def format_comparison_report(comparison:RunComparison) -> str:
    report_lines = [
    "Regression comparison report",
    f"Baseline run: {comparison.baseline_run_id}",
    f"Candidate run: {comparison.candidate_run_id}",
    f"Total cases: {comparison.total_cases}",
    f"Regressions: {comparison.regressions}",
    f"Improvements: {comparison.improvements}",
    f"Unchanged passed: {comparison.unchanged_passed}",
    f"Unchanged failed: {comparison.unchanged_failed}",
    f"Baseline pass rate: {comparison.baseline_pass_rate:.2%}",
    f"Candidate pass rate: {comparison.candidate_pass_rate:.2%}",
    f"Delta pass rate: {comparison.pass_rate_delta*100:+.2f} pp"
]
    regression_details: list[str] = []
    improvement_details: list[str] = []

    for case in comparison.comparisons:
        if case.status == "regression":
            regression_details.append(
                f"- {case.test_id}: PASSED -> FAILED"
            )
        elif case.status == "improvement":
            improvement_details.append(
                f"- {case.test_id}: FAILED -> PASSED"
            )

    report_lines.append("")
    report_lines.append("Regression details:")
    report_lines.extend(regression_details or ["None"])

    report_lines.append("")
    report_lines.append("Improvement details:")
    report_lines.extend(improvement_details or ["None"])

    return "\n".join(report_lines)