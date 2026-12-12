from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv
from .judge_models import JudgeResult, system_prompt
from langchain_core.prompts import ChatPromptTemplate
from ..dataset.models import GoldenTestCase
from collections.abc import Callable

load_dotenv()

def create_judge(model_name:str) -> Callable[[GoldenTestCase,str],JudgeResult]:
    llm_judge = ChatAnthropic(model_name=model_name)
    structured_model = llm_judge.with_structured_output(JudgeResult)

    template = ChatPromptTemplate.from_messages(
        [
            ("system",system_prompt),
            ("human",
            "From the following {question}\n\n," 
            "Evaluate the response generated:\n {actual}\n\n." 
            "using the expected response:\n {expected}.")
        ]
    )

    judge_chain = template | structured_model

    def evaluate_llm_judge(
            test_data: GoldenTestCase,
            actual:str
    ) -> JudgeResult:
        llm_judege_evaluation = judge_chain.invoke({
            "question": test_data.question,
            "expected":test_data.expected_answer,
            "actual":actual})
        return llm_judege_evaluation

    return evaluate_llm_judge