from pydantic import BaseModel, model_validator

class QualityGateResult(BaseModel):
    passed: bool
    violations: list[str]

    @model_validator(mode="after")
    def validate_quality_gate(self):
        if self.passed and len(self.violations) == 0:
            return self
        elif self.passed and len(self.violations) != 0:
            raise ValueError("The quality gate cannot pass and it has violations")
        elif self.passed == False and len(self.violations) == 0:
            raise ValueError("The quality gate cannot be reject and it does not have violations")
        elif self.passed == False and len(self.violations) != 0:
            return self
