from llm_evaluator.reporting.reporting import format_comparison_report
from llm_evaluator.regression.regression_models import RunComparison, CaseComparison
import pytest


case_comparisons = [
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
            ),
]

valid_comparison_data = {
    "baseline_run_id":"run_001",
    "candidate_run_id":"run_002",
    "total_cases":4,
    "regressions":1,
    "improvements":1,
    "unchanged_passed":1,
    "unchanged_failed":1,
    "baseline_pass_rate":0.5,
    "candidate_pass_rate":0.5,
    "pass_rate_delta":0.0,
    "comparisons":case_comparisons
}
def test_format_comparison_report():
    run_comparison = RunComparison(**valid_comparison_data)
    report = format_comparison_report(comparison=run_comparison)
    assert isinstance(report, str)

    assert "Regression comparison report" in report
    assert "Baseline run: run_001" in report
    assert "Candidate run: run_002" in report

    assert "Total cases: 4" in report
    assert "Regressions: 1" in report
    assert "Improvements: 1" in report
    assert "Unchanged passed: 1" in report
    assert "Unchanged failed: 1" in report

    assert "Baseline pass rate: 50.00%" in report
    assert "Candidate pass rate: 50.00%" in report
    assert "Delta pass rate: +0.00 pp" in report

    assert "Regression details:" in report
    assert "- Ex_1: PASSED -> FAILED" in report

    assert "Improvement details:" in report
    assert "- Ex_2: FAILED -> PASSED" in report

    assert "Ex_3" not in report
    assert "Ex_4" not in report
    assert "None" not in report

def test_format_comparison_report_unchanged_results():
    comparison = RunComparison(
        baseline_run_id="run_001",
        candidate_run_id="run_002",
        total_cases=4,
        regressions=0,
        improvements=0,
        unchanged_passed=2,
        unchanged_failed=2,
        baseline_pass_rate=0.5,
        candidate_pass_rate=0.5,
        pass_rate_delta=0.0,
        comparisons=[
            CaseComparison(
                test_id="Ex_1",
                baseline_passed=True,
                candidate_passed=True,
                status="unchanged_passed"
            ),
            CaseComparison(
                test_id="Ex_2",
                baseline_passed=False,
                candidate_passed=False,
                status="unchanged_failed"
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
    )

    report = format_comparison_report(comparison)

    assert isinstance(report, str)
    assert "Baseline run: run_001" in report
    assert "Candidate run: run_002" in report
    assert "Total cases: 4" in report
    assert "Regressions: 0" in report
    assert "Improvements: 0" in report
    assert "Unchanged passed: 2" in report
    assert "Unchanged failed: 2" in report
    assert "Baseline pass rate: 50.00%" in report
    assert "Candidate pass rate: 50.00%" in report
    assert "Delta pass rate: +0.00 pp" in report

    assert "Regression details:\nNone" in report
    assert "Improvement details:\nNone" in report

    assert "PASSED -> FAILED" not in report
    assert "FAILED -> PASSED" not in report

    assert "Ex_1" not in report
    assert "Ex_2" not in report
    assert "Ex_3" not in report
    assert "Ex_4" not in report

@pytest.mark.parametrize(
    "baseline_passed, candidate_passed, status, expected_delta",
    [
        (False, True, "improvement", "+100.00 pp"),
        (True, False, "regression", "-100.00 pp")
    ]
)
def test_format_comparison_report_pass_rate_delta(
    baseline_passed,
    candidate_passed,
    status,
    expected_delta
):
    comparison = RunComparison(
        baseline_run_id="run_001",
        candidate_run_id="run_002",
        total_cases=1,
        regressions=int(status == "regression"),
        improvements=int(status == "improvement"),
        unchanged_passed=0,
        unchanged_failed=0,
        baseline_pass_rate=float(baseline_passed),
        candidate_pass_rate=float(candidate_passed),
        pass_rate_delta=int(candidate_passed) - int(baseline_passed),
        comparisons=[
            CaseComparison(
                test_id="Ex_1",
                baseline_passed=baseline_passed,
                candidate_passed=candidate_passed,
                status=status
            )
        ]
    )

    report = format_comparison_report(comparison)

    assert f"Delta pass rate: {expected_delta}" in report

def test_format_comparison_report_empty():
    comparison = RunComparison(
        baseline_run_id="run_001",
        candidate_run_id="run_002",
        total_cases=0,
        regressions=0,
        improvements=0,
        unchanged_passed=0,
        unchanged_failed=0,
        baseline_pass_rate=0.0,
        candidate_pass_rate=0.0,
        pass_rate_delta=0.0,
        comparisons=[]
    )

    report = format_comparison_report(comparison)

    assert "Total cases: 0" in report
    assert "Baseline pass rate: 0.00%" in report
    assert "Candidate pass rate: 0.00%" in report
    assert "Delta pass rate: +0.00 pp" in report
    assert "Regression details:\nNone" in report
    assert "Improvement details:\nNone" in report