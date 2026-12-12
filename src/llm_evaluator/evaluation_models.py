from pydantic import BaseModel
from typing import Literal



class EvaluationResult(BaseModel):
    test_id:str
    evaluation_type:Literal["deterministic","llm_judge"]
    passed:bool
    reason: str|None = None