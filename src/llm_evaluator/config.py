from pydantic import BaseModel, Field

class EvaluationConfig(BaseModel):
    model_name: str = Field(default="claude-haiku-5-5",min_length=1)
    judge_model_name: str = Field(default="claude-haiku-5-5",min_length=1)
    prompt_version:str = Field(default="v1",min_length=1)
    dataset_version:str = Field(default="v1",min_length=1)

class QualityGateConfig(BaseModel):
    min_pass_rate: float = Field(default=0.80, ge=0, le=1)
    max_pass_rate_drop: float = Field(default=0.05, ge=0, le=1)
    max_regressions: int = Field(default=0, ge=0)