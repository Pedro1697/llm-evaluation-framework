import pytest
from pydantic import ValidationError
from llm_evaluator.regression.regression_models import CaseComparison, RunComparison

@pytest.mark.parametrize(
    "baseline_passed,candidate_passed,status",
    [
        (True,False,"regression"),
        (False,True,"improvement"),
        (True,True,"unchanged_passed"),
        (False,False,"unchanged_failed")
    ]
)
def test_valid_comparison(
    baseline_passed,
    candidate_passed,
    status
):
    case_comparison = CaseComparison(
        test_id="Ex_1",
        baseline_passed=baseline_passed,
        candidate_passed=candidate_passed,
        status=status
    )
    assert isinstance(case_comparison,CaseComparison)
    assert case_comparison.baseline_passed == baseline_passed
    assert case_comparison.candidate_passed == candidate_passed
    assert case_comparison.status == status

@pytest.mark.parametrize(
    "baseline_passed,candidate_passed,status,expected_status",
    [
        (True,False,"improvement","regression"),
        (False,True,"regression","improvement"),
        (True,True,"unchanged_failed","unchanged_passed"),
        (False,False,"unchanged_passed","unchanged_failed")
    ]
)
def test_incosistent_comparison(
    baseline_passed,
    candidate_passed,
    status,
    expected_status
):
    with pytest.raises(ValidationError,match=f"Status not match. Expected status {expected_status}, status got {status}"):
        CaseComparison(
            test_id="Ex_1",
            baseline_passed=baseline_passed,
            candidate_passed=candidate_passed,
            status=status

        )

def test_empty_test_id():
    with pytest.raises(ValidationError):
        CaseComparison(
            test_id="",
            baseline_passed=True,
            candidate_passed=False,
            status="regression"
        )
def test_invalid_status():
    with pytest.raises(ValidationError):
        CaseComparison(
            test_id="",
            baseline_passed=True,
            candidate_passed=False,
            status="unknown"
        )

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

duplicate_case_comparisons = [
    CaseComparison(
        test_id="Ex_1",
        baseline_passed=True,
        candidate_passed=False,
        status="regression"
    ),
    CaseComparison(
            test_id="Ex_1",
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

empty_valid_comparison_data = {
    "baseline_run_id":"run_001",
    "candidate_run_id":"run_002",
    "total_cases":0,
    "regressions":0,
    "improvements":0,
    "unchanged_passed":0,
    "unchanged_failed":0,
    "baseline_pass_rate":0.0,
    "candidate_pass_rate":0.0,
    "pass_rate_delta":0.0,
    "comparisons":[]
}

def test_valid_run_comparison():
    run_comparison = RunComparison(**valid_comparison_data)
    assert isinstance(run_comparison,RunComparison)
    assert valid_comparison_data["total_cases"] == run_comparison.total_cases
    assert valid_comparison_data["baseline_pass_rate"] == run_comparison.baseline_pass_rate
    assert valid_comparison_data["candidate_pass_rate"] == run_comparison.candidate_pass_rate
    assert valid_comparison_data["pass_rate_delta"] == run_comparison.pass_rate_delta
    assert valid_comparison_data["comparisons"] == run_comparison.comparisons
    assert valid_comparison_data["regressions"] == run_comparison.regressions
    assert valid_comparison_data["improvements"] == run_comparison.improvements
    assert valid_comparison_data["unchanged_passed"] == run_comparison.unchanged_passed
    assert valid_comparison_data["unchanged_failed"] == run_comparison.unchanged_failed
    assert valid_comparison_data["baseline_run_id"] == run_comparison.baseline_run_id
    assert valid_comparison_data["candidate_run_id"] == run_comparison.candidate_run_id

def test_incosistent_total_cases():
    copy_valid_comparison_data = valid_comparison_data.copy()
    copy_valid_comparison_data["total_cases"] = 5
    with pytest.raises(ValidationError,match="The total cases not match the number of cases in the comparison"):
        RunComparison(**copy_valid_comparison_data)

def test_inconsistent_classification_total():
    copy_valid_comparison_data = valid_comparison_data.copy()
    copy_valid_comparison_data["regressions"] = 2
    with pytest.raises(ValidationError,match="The total cases not match the sum of the different cases"):
        RunComparison(**copy_valid_comparison_data)

def test_inconsistent_regression_count():
    copy_valid_comparison_data = valid_comparison_data.copy()
    copy_valid_comparison_data["regressions"] = 2
    copy_valid_comparison_data["improvements"] = 0
    with pytest.raises(ValidationError,match="The regression count does not match individual comparisons"):
        RunComparison(**copy_valid_comparison_data)

def test_inconsistent_improvement_count():
    copy_valid_comparison_data = valid_comparison_data.copy()
    copy_valid_comparison_data["unchanged_passed"] = 0
    copy_valid_comparison_data["improvements"] = 2
    with pytest.raises(ValidationError,match="The improvement count does not match individual comparisons"):
        RunComparison(**copy_valid_comparison_data)

def test_inconsistent_unchanged_passed_count():
    copy_valid_comparison_data = valid_comparison_data.copy()
    copy_valid_comparison_data["unchanged_passed"] = 2
    copy_valid_comparison_data["unchanged_failed"] = 0
    with pytest.raises(ValidationError,match="The unchanged passed count does not match individual comparisons"):
        RunComparison(**copy_valid_comparison_data)

def test_duplicate_id():
    copy_valid_comparison_data = valid_comparison_data.copy()
    copy_valid_comparison_data["comparisons"] = duplicate_case_comparisons
    with pytest.raises(ValidationError,match="Duplicate test ID Ex_1"):
        RunComparison(**copy_valid_comparison_data)

def test_inconsistent_baseline_pass_rate():
    copy_valid_comparison_data = valid_comparison_data.copy()
    copy_valid_comparison_data["baseline_pass_rate"] = 0.75
    with pytest.raises(ValidationError,match="The baseline pass rate in the model and the baseline pass rate calculated not match"):
            RunComparison(**copy_valid_comparison_data)

def test_inconsistent_candidate_pass_rate():
    copy_valid_comparison_data = valid_comparison_data.copy()
    copy_valid_comparison_data["candidate_pass_rate"] = 0.75
    with pytest.raises(ValidationError,match="The candidate pass rate in the model and the candidate pass rate calculated not match"):
            RunComparison(**copy_valid_comparison_data)

def test_inconsistent_pass_rate_delta():
    copy_valid_comparison_data = valid_comparison_data.copy()
    copy_valid_comparison_data["pass_rate_delta"] = 0.75
    with pytest.raises(ValidationError,match="Pass rate delta does not match calculated delta"):
            RunComparison(**copy_valid_comparison_data)

def test_empty_valid_run_comparison():
    run_comparison = RunComparison(**empty_valid_comparison_data)
    assert isinstance(run_comparison,RunComparison)
    assert empty_valid_comparison_data["total_cases"] == run_comparison.total_cases
    assert empty_valid_comparison_data["baseline_pass_rate"] == run_comparison.baseline_pass_rate
    assert empty_valid_comparison_data["candidate_pass_rate"] == run_comparison.candidate_pass_rate
    assert empty_valid_comparison_data["pass_rate_delta"] == run_comparison.pass_rate_delta
    assert empty_valid_comparison_data["comparisons"] == run_comparison.comparisons
    assert empty_valid_comparison_data["regressions"] == run_comparison.regressions
    assert empty_valid_comparison_data["improvements"] == run_comparison.improvements
    assert empty_valid_comparison_data["unchanged_passed"] == run_comparison.unchanged_passed
    assert empty_valid_comparison_data["unchanged_failed"] == run_comparison.unchanged_failed
    assert empty_valid_comparison_data["baseline_run_id"] == run_comparison.baseline_run_id
    assert empty_valid_comparison_data["candidate_run_id"] == run_comparison.candidate_run_id


@pytest.mark.parametrize(
    "baseline_pass_rate, candidate_pass_rate",
    [(0.5,0.0),
    (0.0,0.5),
    (0.5,0.5)]
)
def test_empty_comparison_invalid_pass_rates(
    baseline_pass_rate,
    candidate_pass_rate
):
    copy_empty_comparison_data = empty_valid_comparison_data.copy()

    copy_empty_comparison_data["baseline_pass_rate"] = baseline_pass_rate
    copy_empty_comparison_data["candidate_pass_rate"] = candidate_pass_rate
    with pytest.raises(ValidationError,match="The total cases are 0. So the pass rates are 0 for both models"):
        RunComparison(**copy_empty_comparison_data)

def test_empty_comparison_delta():
    copy_empty_comparison_data =empty_valid_comparison_data.copy()
    copy_empty_comparison_data["pass_rate_delta"] = 0.25
    with pytest.raises(ValidationError,match="Pass rate delta does not match calculated delta"):
        RunComparison(**copy_empty_comparison_data)

case_comparisons_positive_delta = [
    CaseComparison(
        test_id="Ex_1",
        baseline_passed=False,
        candidate_passed=True,
        status="improvement"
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

case_comparisons_negative_delta = [
    CaseComparison(
        test_id="Ex_1",
        baseline_passed=True,
        candidate_passed=False,
        status="regression"
    ),
    CaseComparison(
            test_id="Ex_2",
            baseline_passed=True,
            candidate_passed=False,
            status="regression"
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

@pytest.mark.parametrize(
    "regressions,improvements,baseline_pass_rate,candidate_pass_rate,pass_rate_delta,comparisons",
    [
        (0,2,0.25,0.75,0.5,case_comparisons_positive_delta),
        (2,0,0.75,0.25,-0.5,case_comparisons_negative_delta)
    ]
)
def test_valid_pass_rate_delta(regressions,
                               improvements,
                               baseline_pass_rate,
                               candidate_pass_rate,
                               pass_rate_delta,
                               comparisons):
    copy_valid_comparison_data = valid_comparison_data.copy()
    copy_valid_comparison_data["regressions"] = regressions
    copy_valid_comparison_data["improvements"] = improvements
    copy_valid_comparison_data["baseline_pass_rate"] = baseline_pass_rate
    copy_valid_comparison_data["candidate_pass_rate"] = candidate_pass_rate
    copy_valid_comparison_data["pass_rate_delta"] = pass_rate_delta
    copy_valid_comparison_data["comparisons"] = comparisons

    comparison = RunComparison(**copy_valid_comparison_data)
    assert isinstance(comparison,RunComparison)
    assert copy_valid_comparison_data["regressions"] == comparison.regressions
    assert copy_valid_comparison_data["improvements"] == comparison.improvements
    assert copy_valid_comparison_data["baseline_pass_rate"] == comparison.baseline_pass_rate
    assert copy_valid_comparison_data["candidate_pass_rate"] == comparison.candidate_pass_rate
    assert copy_valid_comparison_data["pass_rate_delta"] == comparison.pass_rate_delta


@pytest.mark.parametrize(
    "baseline_run_id,candidate_run_id",
    [
        ("","Ex_02"),
        ("Ex_01","")
    ]
)
def test_empty_run_ids(
    baseline_run_id,
    candidate_run_id
):
    copy_valid_comparison_data = valid_comparison_data.copy()
    copy_valid_comparison_data["baseline_run_id"] = baseline_run_id
    copy_valid_comparison_data["candidate_run_id"] = candidate_run_id
    with pytest.raises(ValidationError):
        RunComparison(**copy_valid_comparison_data)

@pytest.mark.parametrize(
    "field",
    [
        "total_cases",
        "regressions",
        "improvements",
        "unchanged_passed",
        "unchanged_failed"
    ]
)
def test_negative_counters(field):
    copy_valid_comparison_data = valid_comparison_data.copy()
    copy_valid_comparison_data[field] = -1
    with pytest.raises(ValidationError):
        RunComparison(**copy_valid_comparison_data)

@pytest.mark.parametrize(
    "field",
    ["baseline_pass_rate","candidate_pass_rate"]
)
@pytest.mark.parametrize(
    "value",
    [-0.1,1.1]
)
def test_invalid_pass_rate_range(field,value):
     copy_valid_comparison_data = valid_comparison_data.copy()
     copy_valid_comparison_data[field] = value
     with pytest.raises(ValidationError):
        RunComparison(**copy_valid_comparison_data)
    

@pytest.mark.parametrize(
    "value",
    [
        -1.1,
        1.1
    ]
)
def test_invalid_delta_range(value):
    copy_valid_comparison_data = valid_comparison_data.copy()
    copy_valid_comparison_data["pass_rate_delta"] = value
    with pytest.raises(ValidationError):
        RunComparison(**copy_valid_comparison_data)
