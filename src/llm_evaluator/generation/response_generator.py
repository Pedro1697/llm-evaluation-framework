from collections.abc import Callable
from ..dataset.models import GoldenTestCase

def generate_responses(
        test_cases: list[GoldenTestCase],
        generator: Callable[[str],str]
) -> dict[str,str]:
    generated_answers:dict[str,str] = {}
    for test_case in test_cases:
        generated_answer = generator(test_case.question)
        generated_answers[test_case.id] = generated_answer

    return generated_answers