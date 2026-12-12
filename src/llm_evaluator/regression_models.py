from pydantic import BaseModel, Field, model_validator
from typing import Literal
from collections import Counter
from math import isclose
class CaseComparison(BaseModel):
    test_id: str = Field(min_length=1)
    baseline_passed: bool
    candidate_passed: bool
    status: Literal["regression","improvement","unchanged_passed","unchanged_failed"]

    @model_validator(mode="after")
    def validate_comparison(self):
        if self.baseline_passed  and self.candidate_passed == False:
            expected_status = "regression"
        elif self.baseline_passed == False and self.candidate_passed:
            expected_status= "improvement"
        elif self.baseline_passed and self.candidate_passed:
            expected_status = "unchanged_passed"
        else:
            expected_status = "unchanged_failed"

        if self.status != expected_status:
            raise ValueError(
                f"Status not match. Expected status {expected_status}, status got {self.status}") 
        
        return self

class RunComparison(BaseModel):
    baseline_run_id: str = Field(min_length=1)
    candidate_run_id: str = Field(min_length=1)
    total_cases: int = Field(ge=0)
    regressions: int = Field(ge=0)
    improvements: int = Field(ge=0)
    unchanged_passed: int = Field(ge=0)
    unchanged_failed: int = Field(ge=0)
    baseline_pass_rate: float = Field(ge=0,le=1)
    candidate_pass_rate: float = Field(ge=0,le=1)
    pass_rate_delta: float = Field(ge=-1,le=1)
    comparisons: list[CaseComparison]

    @model_validator(mode="after")
    def validate_run_comparison(self):
        T = self.regressions + self.improvements + self.unchanged_passed + self.unchanged_failed
        # T = total classified cases

        if self.total_cases != len(self.comparisons):
            raise ValueError("The total cases not match the number of cases in the comparison")
        if self.total_cases != T:
            raise ValueError("The total cases not match the sum of the different cases")

        unique_ids: set[str] = set()
        for case in self.comparisons:
            if case.test_id in unique_ids:
                raise ValueError(f"Duplicate test ID {case.test_id}") 
            unique_ids.add(case.test_id)


        counts = Counter(case.status for case in self.comparisons)

        if counts["regression"] != self.regressions:
            raise ValueError("The regression count does not match individual comparisons")
        elif counts["improvement"] != self.improvements:
            raise ValueError("The improvement count does not match individual comparisons")
        elif counts["unchanged_passed"] != self.unchanged_passed:
            raise ValueError("The unchanged passed count does not match individual comparisons")
        elif counts["unchanged_failed"] != self.unchanged_failed:
                    raise ValueError("The unchanged failed count does not match individual comparisons")

        if self.total_cases == 0:
             if self.baseline_pass_rate != 0 or self.candidate_pass_rate !=0:
                raise ValueError("The total cases are 0. So the pass rates are 0 for both models")
        else:
            baseline_pass_rate_cal = (counts["regression"]+counts["unchanged_passed"])/self.total_cases
            candidate_pass_rate_cal = (counts["improvement"]+counts["unchanged_passed"])/self.total_cases
            if not isclose(self.baseline_pass_rate,baseline_pass_rate_cal):
                raise ValueError("The baseline pass rate in the model and the baseline pass rate calculated not match")
            if not isclose(self.candidate_pass_rate,candidate_pass_rate_cal):
                raise ValueError("The candidate pass rate in the model and the candidate pass rate calculated not match")

        expected_delta = self.candidate_pass_rate - self.baseline_pass_rate

        if not isclose(self.pass_rate_delta, expected_delta, abs_tol=1e-9):
            raise ValueError(
                "Pass rate delta does not match calculated delta"
                )

        return self

    
