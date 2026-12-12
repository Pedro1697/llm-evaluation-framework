from pydantic import BaseModel, Field, model_validator
from math import isclose

class EvaluationMetrics(BaseModel):
    total_cases: int = Field(ge=0)
    passed_cases: int = Field(ge=0)
    failed_cases: int = Field(ge=0)
    pass_rate:float = Field(ge=0,le=1)

    @model_validator(mode="after")
    def validate_metrics(self):
        if self.passed_cases + self.failed_cases != self.total_cases:
            raise ValueError("The cases tested are different from the total cases in the dataset")
        elif self.total_cases == 0:
            if self.pass_rate !=0:
                raise ValueError("The pass rate cannot be different from 0.0 because we do not have any case to evaluate")
        elif not isclose(self.pass_rate,self.passed_cases/self.total_cases):
            raise ValueError("The percentage between the pass rate and the passed cases/total cases do not match")

        return self