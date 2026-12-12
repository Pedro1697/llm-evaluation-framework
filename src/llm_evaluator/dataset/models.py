from pydantic import BaseModel, Field, model_validator
from typing import Literal

class GoldenTestCase(BaseModel):
    id: str = Field(min_length=1)
    category: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_answer: str | dict[str,str]
    evaluation_type :Literal["deterministic","llm_judge"]
    source_url: str
    validation_rule: str  | None = None

    @model_validator(mode="after")
    def validate_evaluation_rule(self):
        rules = {"numeric_equal","exact_match","json_exact"}
        if self.evaluation_type == "deterministic" and not self.validation_rule:
            raise ValueError("Deterministic evaluation requires a validation rule")
        elif self.evaluation_type == "deterministic" and  self.validation_rule:
            if self.validation_rule in rules:
                return self
            elif self.validation_rule.startswith("two_sentences_and_phrase:"):
                phrase = self.validation_rule.split(":",1)[1].strip()
                if phrase:
                    return self
            
            raise ValueError(f"Unsupported validation rule: {self.validation_rule}" )
        elif self.evaluation_type == "llm_judge" and  isinstance(self.expected_answer,dict):
            raise ValueError("Llm as judge only accepts str as expected answer")


        return self

    