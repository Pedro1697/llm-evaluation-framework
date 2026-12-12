from langchain_anthropic import ChatAnthropic
from dotenv import load_dotenv
from collections.abc import Callable

load_dotenv()


def create_generator(model_name: str) -> Callable[[str], str]:
    llm = ChatAnthropic(model_name=model_name)

    def generate_answer(question: str) -> str:
        ai_answer = llm.invoke(question)
        return ai_answer.text

    return generate_answer