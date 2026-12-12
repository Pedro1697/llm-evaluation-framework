from llm_evaluator.generation.response_generator import generate_responses
from llm_evaluator.dataset.models import GoldenTestCase
from unittest.mock import Mock
import pytest

dataset = [
    GoldenTestCase(

    id = "ATT_011",
    category = "mathematical",
    question = "In scaled dot-product attention, the query-key dot product is 18 and the key dimension is 36. What is the scaled score before softmax? Return only the number.",
    expected_answer = "3",
    evaluation_type = "deterministic",
    source_url = "https://d2l.ai/chapter_attention-mechanisms-and-transformers/attention-scoring-functions.html",
    validation_rule = "numeric_equal"  ),

    GoldenTestCase(
        id="ATT_002",
        category="factual",
        question="What are queries in attention?",
        expected_answer="Queries represent the information being sought.",
        evaluation_type="llm_judge",
        source_url="https://d2l.ai/",
        validation_rule=None
    )
]

def dummy_generator(question:str) -> str:
    return f"Generated answer for: {question}"

def test_generate_responses_success():
    answers = generate_responses(test_cases=dataset,generator=dummy_generator)
    assert isinstance(answers,dict)
    assert len(answers) == 2
    for test_case in dataset:
        assert test_case.id in answers
        assert answers[test_case.id] == f"Generated answer for: {test_case.question}"


def test_generate_responses_empty_dataset():
    empty_dataset: list[GoldenTestCase] = []
    mock_generator = Mock()
    answers = generate_responses(test_cases=empty_dataset,generator=mock_generator)
    assert isinstance(answers,dict)
    assert len(answers) == 0
    mock_generator.assert_not_called()
   
def test_generate_responses_failure():
    mock_generator = Mock()
    mock_generator.side_effect = RuntimeError("Generation failed")
    with pytest.raises(RuntimeError,match="Generation failed"):
        generate_responses(test_cases=dataset,generator=mock_generator)
    mock_generator.assert_called_once_with(
        dataset[0].question
    )